"""Frozen inference for pre-aggregated windows in raw feature units."""

import json, time
import torch, numpy as np
from scipy.special import expit
from .detector import PA, Dense, dist, states


class Frozen:
    def __init__(self, path, device="cpu"):
        read = lambda n: json.loads((path / n).read_text())
        c = read("config.json")
        self.c = c
        self.device = device
        self.params = read("calibration.json")
        prep = read("preprocess.json")
        self.center = np.array(prep["center"])
        self.scale = np.array(prep["scale"])
        self.median = np.array([prep["medians"][x] for x in prep["features"]])
        if len(self.median) < len(self.center):
            self.median = np.r_[self.median, 0.0]
        self.temp = c["temporal"]
        self.w = c["window"] if self.temp else 1
        d = len(self.center)
        self.nets = []
        for k in range(c["members"]):
            net = PA(self.w, d, c) if self.temp else Dense(1, d, min(12, c["latent"]))
            net.load_state_dict(
                torch.load(
                    path / f"member_{k}.pt", map_location="cpu", weights_only=True
                )
            )
            self.nets.append(
                (net.to(device).eval(), dict(np.load(path / f"ref_{k}.npz")))
            )
        self.reset()

    def reset(self):
        self.persist = np.zeros(len(self.nets))
        self.prev = self.h = 0

    @torch.no_grad()
    def predict(self, raw):
        if raw.shape != (self.w, len(self.center)):
            raise ValueError("Unexpected window shape")
        a = np.where(np.isfinite(raw), raw, self.median)
        v = torch.tensor(
            np.clip((a - self.center) / self.scale, -1000, 1000),
            dtype=torch.float32,
            device=self.device,
        )[None]
        probs = []
        par = self.params
        for k, (net, ref) in enumerate(self.nets):
            out, z = net(v)
            err = (out - v).square().mean().item()
            pair = dist(np.c_[[err], z.cpu().numpy()], ref["mu"], ref["inv"])[0]
            lo, hi = ref["q"]
            q = np.clip((pair - lo) / (hi - lo + 1e-9), 0, 1)
            if self.temp:
                self.persist[k] = self.c["rho"] * self.persist[k] + (
                    1 - self.c["rho"]
                ) * (err > ref["tau"])
            a, b = par["ab"][k]
            probs.append(expit(a * (np.r_[q, self.persist[k]] @ par["weights"]) + b))
        p = float(np.mean(probs))
        u = float(np.std(probs))
        P = float(self.persist.mean())
        l, h, b, f = par["thresholds"]
        self.h = self.h + 1 if p < l else 0
        if self.temp and p >= h and u <= b and P >= f:
            self.prev = 2
        elif self.prev in (2, 3) and 1 <= self.h < 3:
            self.prev = 3
        elif p < l and P < f:
            self.prev = 0
        else:
            self.prev = 1
        return dict(
            p=p, u=u, P=P, state=self.prev, risk=p * (1 - u), pred=int(p >= par["cut"])
        )


def benchmark(path, x, m, c):
    model = Frozen(path, c["device"])
    ids = np.flatnonzero(m.split == "test")[:100]
    for _ in range(3):
        model.predict(x[ids[0]] * model.scale + model.center)
    times = []
    last = None
    for i in ids:
        if m.session.iloc[i] != last:
            model.reset()
            last = m.session.iloc[i]
        raw = x[i] * model.scale + model.center
        if c["device"] == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model.predict(raw)
        if c["device"] == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    np.savetxt(path / "timing.csv", times, header="ms", comments="")
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "parameters": sum(p.numel() for n, _ in model.nets for p in n.parameters()),
    }

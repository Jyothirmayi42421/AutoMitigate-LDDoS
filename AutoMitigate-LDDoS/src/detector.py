"""Algorithms 1 and 2. All fitted statistics originate in the development splits."""

import copy, itertools, json, time
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.special import expit
from scipy.signal import lfilter
from sklearn.metrics import average_precision_score, f1_score


class Block(nn.Module):
    def __init__(self, a, b, d):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ConstantPad1d((2 * d, 0), 0),
            nn.Conv1d(a, b, 3, dilation=d),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.skip = nn.Linear(a, b) if a != b else nn.Identity()
        self.norm = nn.LayerNorm(b)

    def forward(self, x):
        return self.norm(self.skip(x) + self.conv(x.transpose(1, 2)).transpose(1, 2))


class PA(nn.Module):
    def __init__(self, w, d, c):
        super().__init__()
        self.emb = nn.Linear(d, 128)
        self.pos = nn.Parameter(0.02 * torch.randn(w, 128))
        self.enc = nn.Sequential(Block(128, 128, 1), Block(128, 64, 2))
        self.attn = (
            nn.MultiheadAttention(64, 4, batch_first=True) if c["attention"] else None
        )
        self.register_buffer("mask", torch.ones(w, w, dtype=torch.bool).triu(1))
        self.norm = nn.LayerNorm(64)
        self.z = nn.Linear(64, c["latent"])
        self.up = nn.Linear(c["latent"], 64)
        self.dp = nn.Parameter(0.02 * torch.randn(w, 64))
        self.dec = nn.Sequential(Block(64, 64, 1), Block(64, 64, 2), nn.Linear(64, d))

    def forward(self, x):
        h = self.enc(nn.functional.gelu(self.emb(x)) + self.pos)
        if self.attn:
            h = self.norm(
                h + self.attn(h, h, h, attn_mask=self.mask, need_weights=False)[0]
            )
        z = self.z(h.mean(1))
        return self.dec(self.up(z)[:, None] + self.dp), z


class Dense(nn.Module):
    def __init__(self, w, d, z):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Flatten(), nn.Linear(w * d, 128), nn.GELU(), nn.Linear(128, z)
        )
        self.dec = nn.Sequential(nn.Linear(z, 128), nn.GELU(), nn.Linear(128, w * d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z).view_as(x), z


def fit(net, x, m, c, supervised=False):
    dev = c["device"]
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"])
    clean = np.ones(len(m), bool) if supervised else m.clean.to_numpy()
    tr = np.where((m.split == "train") & clean)[0]
    va = np.where((m.split == "select") & clean)[0]
    if not len(va):
        raise ValueError("Need clean model-selection windows")
    y = torch.tensor(m.y.values, dtype=torch.float32)
    best = float("inf")
    hist = []
    for epoch in range(c["epochs"]):
        losses = []
        for train, ids in [(True, np.random.permutation(tr)), (False, va)]:
            net.train(train)
            total = 0
            with torch.set_grad_enabled(train):
                for i in range(0, len(ids), c["batch"]):
                    j = ids[i : i + c["batch"]]
                    v = torch.from_numpy(x[j]).to(dev)
                    pred = net(v)
                    loss = (
                        nn.functional.binary_cross_entropy_with_logits(
                            pred, y[j].to(dev)
                        )
                        if supervised
                        else (pred[0] - v).square().mean()
                    )
                    if train:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                        opt.step()
                    total += loss.item() * len(j)
            losses.append(total / len(ids))
        hist.append(losses)
        if losses[1] < best:
            best = losses[1]
            saved = copy.deepcopy(net.state_dict())
            at = epoch
        if not np.isfinite(losses).all():
            raise FloatingPointError("Nonfinite training loss")
        if epoch - at >= c["patience"]:
            break
    net.load_state_dict(saved)
    net.eval()
    return hist


@torch.no_grad()
def infer(net, x, c, sup=False):
    res = []
    for v in torch.from_numpy(x).split(c["batch"]):
        v = v.to(c["device"])
        o = net(v)
        if sup:
            res.append(o.cpu().numpy())
        else:
            res.append(
                torch.cat([(v - o[0]).square().mean((1, 2))[:, None], o[1]], 1)
                .cpu()
                .numpy()
            )
    return np.concatenate(res)


def reference(a, m, c):
    tr = ((m.split == "train") & m.clean).values
    va = ((m.split == "select") & m.clean).values
    z = a[tr, 1:]
    mu = z.mean(0)
    cov = np.atleast_2d(np.cov(z.T))
    k = c["shrink"]
    inv = np.linalg.inv(
        (1 - k) * cov + k * np.diag(cov.diagonal()) + 1e-6 * np.eye(len(mu))
    )
    raw = dist(a, mu, inv)
    return dict(
        mu=mu,
        inv=inv,
        q=np.percentile(raw[tr], [5, 95], axis=0),
        tau=np.percentile(a[va, 0], 99),
    )


def dist(a, mu, inv):
    z = a[:, 1:] - mu
    return np.c_[a[:, 0], np.sqrt(np.maximum(0, ((z @ inv) * z).sum(1)))]


def components(a, m, ref, c, temporal):
    v = dist(a, ref["mu"], ref["inv"])
    lo, hi = ref["q"]
    p = np.zeros(len(m))
    rho = c["rho"]
    if temporal:
        for ix in m.groupby(["split", "session"]).indices.values():
            p[ix] = lfilter([1 - rho], [1, -rho], (a[ix, 0] > ref["tau"]).astype(float))
    return np.c_[np.clip((v - lo) / (hi - lo + 1e-9), 0, 1), p]


def calibrate(score, y):
    def loss(ab):
        z = ab[0] * score + ab[1]
        return (np.logaddexp(0, z) - y * z).mean() + 1e-7 * np.sum(ab**2)

    return minimize(
        loss, [1.0, 0.0], bounds=[(0, None), (None, None)], method="L-BFGS-B"
    ).x


def states(p, u, pers, th, temporal=True):
    lo, hi, um, pm = th
    prev = 0
    h = 0
    result = []
    for a, b, d in zip(p, u, pers):
        h = h + 1 if a < lo else 0
        if a >= hi and b <= um and (d >= pm or not temporal):
            prev = 2
        elif prev in (2, 3) and 1 <= h < 3:
            prev = 3
        elif a < lo and d < pm:
            prev = 0
        else:
            prev = 1
        result.append(prev)
    return np.array(result)


def select_cut(y, p):
    from sklearn.metrics import precision_recall_curve

    pr, rc, t = precision_recall_curve(y, p)
    return float(t[np.argmax((2 * pr * rc / (pr + rc + 1e-12))[:-1])])


def score(comp, m, c, temporal, variant="PA-TDAE", fixed=None):
    if variant == "single":
        comp = comp[:1]
    y = m.y.values
    sel = m.split.eq("select").values
    cal = m.split.eq("cal").values
    val = m.split.eq("threshold").values
    w = np.array(c["weights"] if temporal else [0.62, 0.38, 0.0])
    if c["tune"] and fixed is None and temporal:
        v = comp[:, sel].mean(0)
        w = max(
            (
                np.array([i, j, 20 - i - j]) / 20
                for i in range(21)
                for j in range(21 - i)
            ),
            key=lambda a: average_precision_score(y[sel], v @ a),
        )
    if variant == "no_latent":
        w[1] = 0
    if variant == "no_persistence":
        w[2] = 0
    if variant == "reconstruction":
        w = np.array([1.0, 0.0, 0.0])
    w = w / w.sum() if fixed is None else np.array(fixed["weights"])
    s = comp @ w
    ab = (
        np.array(fixed["ab"])
        if fixed
        else np.array([calibrate(a[cal], y[cal]) for a in s])
    )
    prob = (
        s if variant == "uncalibrated" else expit(ab[:, 0, None] * s + ab[:, 1, None])
    )
    p = prob.mean(0)
    u = prob.std(0)
    pers = comp[:, :, 2].mean(0) if w[2] else np.zeros(len(p))
    th = fixed["thresholds"] if fixed else c["thresholds"]
    if c["tune"] and temporal and fixed is None:

        def quality(t):
            l, h, b, f = t
            z = (p[val] >= h) & (u[val] <= b) & (pers[val] >= f)
            return f1_score(y[val], z) + 0.1 * f1_score(y[val], p[val] >= l)

        th = list(
            max(
                itertools.product(
                    [0.25, 0.35, 0.45],
                    [0.6, 0.75, 0.85],
                    [0.05, 0.08, 0.15],
                    [0.3, 0.45, 0.6],
                ),
                key=quality,
            )
        )
    cut = fixed["cut"] if fixed else select_cut(y[val], p[val])
    out = m.assign(
        p=p, u=u, P=pers, risk=p * (1 - u), pred=(p >= cut).astype(int), state=0
    )
    for ix in m.groupby(["split", "session"]).indices.values():
        out.loc[ix, "state"] = (
            states(p[ix], u[ix], pers[ix], th, bool(w[2]))
            if temporal
            else np.where(p[ix] >= th[0], 1, 0)
        )
    return out, dict(weights=w.tolist(), ab=ab.tolist(), thresholds=th, cut=cut)


def ensemble(x, m, c, path, temporal, resume):
    allc = []
    hist = []
    for k in range(c["members"]):
        seed = c["seed"] * 100 + k
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = (
            PA(*x.shape[1:], c)
            if temporal
            else Dense(*x.shape[1:], min(12, c["latent"]))
        )
        file = path / f"member_{k}.pt"
        stats = path / f"ref_{k}.npz"
        if resume and stats.exists() and file.exists():
            net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            net.to(c["device"]).eval()
            ref = dict(np.load(stats))
            h = ref.pop("history")
            a = infer(net, x, c)
        else:
            h = fit(net, x, m, c)
            a = infer(net, x, c)
            ref = reference(a, m, c)
            torch.save(net.state_dict(), file)
            np.savez(stats, **ref, history=h)
        hist.extend([[k, i, *v] for i, v in enumerate(h)])
        allc.append(components(a, m, ref, c, temporal))
        if k == 0:
            np.save(path / "embedding.npy", a[:, 1:])
    np.savetxt(
        path / "loss.csv",
        hist,
        delimiter=",",
        header="member,epoch,train,validation",
        comments="",
    )
    comp = np.stack(allc)
    np.save(path / "components.npy", comp)
    out, params = score(comp, m, c, temporal)
    (path / "calibration.json").write_text(json.dumps(params, indent=2))
    return out, comp, params

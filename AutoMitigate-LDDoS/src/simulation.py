"""Numerical service simulator. No sockets, packet generation or host operations."""

import numpy as np
import gymnasium as gym
from .detector import states


def profiles(frame, split):
    data = frame[frame.split == split]
    # Index contiguous segments so resampling never continues across a session boundary.
    pool = {}
    for fam, g in data.groupby("family"):
        values = g[["p", "u", "P", "work"]].to_numpy(float)
        cut = np.r_[
            True,
            (np.diff(g.index) != 1)
            | (g.session.to_numpy()[1:] != g.session.to_numpy()[:-1]),
        ]
        segment = np.cumsum(cut) - 1
        end = np.r_[np.flatnonzero(cut)[1:], len(g)][segment]
        pool[fam] = (values, end)
    return pool


def allowed(obs, state, flag, upper, c):
    lo, hi, um, pm = c["thresholds"]
    ok = obs[0] >= lo and (not c["mask"] or obs[1] <= um)
    a = np.array([True, True, ok, ok, state == 2 and flag], bool)
    if c["bound"]:
        a[2:] &= np.asarray(upper) <= c["budget"]
    return a


class Service(gym.Env):
    """Workload queue with source-level requests and completion timestamps."""

    def __init__(self, pool, c):
        self.pool = pool
        self.c = c
        self.fams = sorted(set(pool) - {"benign"})
        self.action_space = gym.spaces.Discrete(5)
        self.observation_space = gym.spaces.Box(
            0, np.finfo(np.float32).max, (8,), np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        c = self.c
        n = c["episode"]
        self.t = 0
        self.family = self.fams[(seed or 0) % len(self.fams)]
        self.on = int(n * 0.2)
        self.off = int(n * 0.8)
        self.active = (np.arange(n) >= self.on) & (np.arange(n) < self.off)
        if c.get("free"):
            self.active[:] = False
        if c.get("bursts"):
            self.active[int(n * 0.42) : int(n * 0.56)] = False
        nb = int(r.integers(40, 81))
        na = int(r.integers(5, 21))
        self.bad = np.arange(nb + na) >= nb
        # One simulated identity per source. The observation only sees group scores.
        self.order = r.permutation(nb + na)
        self.available = r.random(nb + na) > 0.08
        stride = max(1, round(c["stride"] / 4))
        warm = int(np.ceil(c["window"] / 4))
        fresh = np.arange(warm, n, stride)
        l = len(fresh)
        if not l:
            raise ValueError("episode shorter than first observation")

        def sample(f, num):
            bank = self.pool[f]
            if isinstance(bank, tuple):
                bank, stop = bank
            else:
                stop = np.full(len(bank), len(bank))
            # Bootstrap contiguous frozen score trajectories per simulated source.
            ids = r.integers(len(bank), size=num)
            result = []
            for _ in range(l):
                result.append(bank[ids])
                ids = np.where(
                    ids + 1 < stop[ids], ids + 1, r.integers(len(bank), size=num)
                )
            return np.stack(result)

        a = np.concatenate([sample("benign", nb), sample(self.family, na)], 1)
        a[~self.active[fresh], nb:] = sample("benign", na)[~self.active[fresh]]
        ix = np.maximum(0, np.searchsorted(fresh, np.arange(n), side="right") - 1)
        self.probs = a[ix, :, 0].copy()
        self.probs[:warm] = 0
        # Maximum among active source-group probabilities, with corresponding U and P.
        best = a[
            np.arange(l),
            np.where(self.active[fresh, None] | ~self.bad, a[:, :, 0], -1).argmax(1),
            :3,
        ]
        self.det = best[ix].copy()
        self.det[:warm] = 0
        self.state = states(
            best[:, 0],
            best[:, 1] if c["mask"] else np.zeros(l),
            best[:, 2],
            c["thresholds"],
        )[ix]
        self.state[:warm] = 0
        w = np.maximum(a[ix, :, 3], 0.05) * r.uniform(0.8, 1.2, (n, nb + na))
        for sl, b in [
            (slice(0, nb), r.uniform(0.55, 0.75, n) * c["demand"]),
            (slice(nb, None), r.uniform(0.15, 0.45, n) * c["intensity"] * self.active),
        ]:
            w[:, sl] *= (b * 1200 / w[:, sl].sum(1))[:, None]
        self.w = w
        self.hold = np.maximum(
            1,
            np.round(
                c["holding"]
                * r.uniform(
                    *((20, 120) if self.family in ("http", "slowloris") else (2, 10)),
                    size=n
                )
            ),
        ).astype(int)
        self.closes = np.zeros(n + max(self.hold.max(), 4) + 1)
        self.expiry = np.zeros(nb + na, int)
        self.until = np.zeros_like(self.expiry)
        self.h = 0
        self.queue = []
        self.buf = 0
        self.delay = c["base_ms"]
        self.delivery = 1
        self.prev = 0
        self.done_times = []
        self.last_eta = np.ones(nb + na)
        self.served = 0.0
        self.offered = 0.0
        return self.observe(), {}

    def observe(self):
        i = self.t
        c = self.c
        p = self.probs[i]
        w = self.w[i]
        lo, hi, *_ = c["thresholds"]
        self.high = (p >= hi) & (w > 0)
        self.mid = (p >= lo) & ~self.high & (w > 0)
        self.target = self.high & self.available & (i >= self.until)
        self.flag = bool(self.target.any())
        self.status = int(self.state[i])
        self.shares = np.array([w[self.high].sum(), w[self.mid].sum()]) / w.sum()
        self.obs = np.array(
            [
                *self.det[i],
                w.sum() / 1200,
                self.buf / c["buffer"],
                self.delay / c["sla_ms"],
                self.delivery,
                self.prev / 4,
            ],
            dtype="f",
        )
        return self.obs

    def inputs(self):
        return np.hstack(
            (
                np.tile(self.obs, (3, 1)),
                np.eye(5)[2:],
                np.tile([*self.shares, self.flag], (3, 1)),
            )
        ).astype("f")

    def step(self, action):
        t = self.t
        c = self.c
        w = self.w[t]
        bad = self.bad
        act = int(action)
        if not self.action_space.contains(act):
            raise ValueError("unknown action")
        eta = np.ones(len(w))
        if act == 2:
            eta[self.high if self.high.any() else self.mid] = 0.5
        if act == 4:
            self.expiry[self.target] = t + c["block"]
            self.until[self.target] = t + c["block"] + c["probation"]
        eta[self.expiry > t] = 0
        lag = c["delay_ms"] / 1000
        adm = w * ((1 - lag) * eta + lag * self.last_eta)
        self.last_eta = eta
        attack = w[bad].sum()
        ben = w[~bad].sum()
        AS = 1 - adm[bad].sum() / attack if attack else 0.0
        LP = adm[~bad].sum() / ben if ben else 1.0
        mu = c["capacity"] * max(1e-6, 1 - c["chi"] * self.h / c["connections"])
        self.h = max(0, self.h - self.closes[t])
        # An expected connection per active source per interval, scaled by admission.
        opening = np.divide(adm, w, out=np.zeros_like(w), where=w > 0)
        ratio = min(1, (c["connections"] - self.h) / max(1e-9, opening.sum()))
        ratio = max(0, ratio)
        self.h += opening.sum() * ratio
        self.closes[t + 2] += opening[~bad].sum() * ratio
        self.closes[t + self.hold[t]] += opening[bad].sum() * ratio
        self.offered += (w[~bad] > 0).sum()
        before = self.buf
        self.served_step = 0
        lowdone = 0
        risk = self.high * 2 + self.mid
        for j in self.order:
            if adm[j] * ratio > 0:
                self.queue.append(
                    [risk[j], t, bad[j], adm[j] * ratio, opening[j] * ratio]
                )
        # Stable FIFO. Ties are ordered by an episode-specific source permutation.
        self.queue.sort(key=lambda a: (a[0], a[1]) if act == 3 else (a[1],))
        capacity = mu
        remaining = c["buffer"]
        q = []
        for group, start, mal, mass, num in self.queue:
            take = min(capacity, mass)
            capacity -= take
            keep = min(remaining, mass - take)
            remaining -= keep
            if take and not mal and take >= mass:
                self.served_step += num
                self.done_times.append(
                    ((t - start + 1 - capacity / mu) * 1000 + c["base_ms"], num)
                )
            if take and group == 0:
                lowdone += take
            if keep > 1e-9:
                q.append([group, start, mal, keep, num * keep / (mass - take)])
        self.queue = q
        self.buf = c["buffer"] - remaining
        self.served += self.served_step
        drop = adm.sum() * (1 - ratio) + max(
            0, before + adm.sum() * ratio - mu - self.buf
        )
        self.delay = c["base_ms"] + 1000 * self.buf / mu
        self.delivery = min(1, lowdone / max(1e-8, w[risk == 0].sum()))
        sv = float(self.delay > c["sla_ms"] or self.buf / c["buffer"] > c["queue_sla"])
        dl = np.clip(self.delay / c["sla_ms"] - 1, 0, 1)
        cost = [0, 0.15, 0.25, 0.20, 0.35][act] + 0.10 * (act != self.prev)
        reward = 0.30 * AS + c["lp"] * LP - 0.15 * dl - 0.10 * cost - 0.15 * sv
        info = dict(
            AS=AS,
            LP=LP,
            SV=sv,
            delay=self.delay,
            queue=self.buf,
            connections=self.h,
            offered_attack=attack,
            admitted_attack=adm[bad].sum(),
            offered_benign=ben,
            admitted_benign=adm[~bad].sum(),
            drop=drop,
            action=act,
            state=self.status,
            switched=int(act != self.prev),
            cost=cost,
            reward=reward,
            throughput=mu - capacity,
            blocked=int((self.expiry > t).sum()),
        )
        self.prev = act
        self.t += 1
        end = self.t == c["episode"]
        return (
            (np.zeros(8, "f") if end else self.observe()),
            float(reward),
            end,
            False,
            info,
        )

    def p95(self):
        if not self.done_times:
            return np.nan
        t, w = np.array(sorted(self.done_times)).T
        return t[np.searchsorted(np.cumsum(w), 0.95 * w.sum())]

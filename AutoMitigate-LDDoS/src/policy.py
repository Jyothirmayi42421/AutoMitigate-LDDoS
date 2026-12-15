"""Algorithm 3. Quantile calibration, masked actor critic and paired evaluation."""

import numpy as np, torch, pandas as pd, time, copy
from torch import nn
from torch.distributions import Categorical
from .simulation import Service, allowed


def mlp(n, a, b, out):
    return nn.Sequential(
        nn.Linear(n, a), nn.GELU(), nn.Linear(a, b), nn.GELU(), nn.Linear(b, out)
    )


def margin(res, alpha):
    k = int(np.ceil((len(res) + 1) * (1 - alpha)))
    return float(np.partition(res, k - 1)[k - 1]) if k <= len(res) else 1.0


def collect(env, n, seed):
    r = np.random.default_rng(seed)
    xs = []
    ys = []
    end = True
    i = 0
    while len(xs) < n:
        if end:
            env.reset(seed=seed + i)
            i += 1
        explore = r.random() < 0.2
        a = int(r.integers(2, 5) if explore else r.integers(2))
        if explore:
            xs.append(env.inputs()[a - 2])
        _, _, end, _, info = env.step(a)
        if explore:
            ys.append(1 - info["LP"])
    return torch.tensor(np.array(xs)), torch.tensor(ys, dtype=torch.float32)


def collateral(train, val, c, path, resume):
    torch.manual_seed(c["seed"])
    net = nn.Sequential(mlp(16, 64, 32, 1), nn.Sigmoid())
    file = path / "collateral.pt"
    if resume and file.exists():
        saved = torch.load(file, weights_only=True)
        net.load_state_dict(saved["net"])
        return net.eval(), saved["q"]
    x, y = collect(train, c["tuples"], c["seed"] * 100000)
    v, u = collect(val, c["cal_tuples"], c["seed"] * 100000 + 20000)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(c["cost_epochs"]):
        for j in torch.randperm(len(y)).split(256):
            r = y[j] - net(x[j]).flatten()
            loss = torch.maximum(c["quantile"] * r, (c["quantile"] - 1) * r).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        res = (u - net(v).flatten()).numpy()
    q = margin(res, c["alpha"])
    torch.save(dict(net=net.state_dict(), q=q), file)
    np.savez(path / "calibration_residuals.npz", residual=res, margin=q)
    return net.eval(), q


@torch.no_grad()
def choose(env, safety, kind, model=None, greedy=False):
    c = env.c
    o = env.obs
    net, q = safety
    bound = np.clip(
        net(torch.from_numpy(env.inputs())).flatten().numpy()
        + (q if c["conformal"] else 0),
        0,
        1,
    )
    mask = allowed(o, env.status, env.flag, bound, c)
    if kind in ["PPO", "Lagrangian", "rule", "fixed", "none"]:
        mask[:] = True
        mask[4] = env.flag
    if c["recovery"] and env.status == 3 and kind in ["UC-PPO", "safe-rule"]:
        mask[2:] = False
        # One inspection interval is available after a restrictive action.
        if env.prev < 2:
            mask[1] = False
    if model is None:
        if kind == "none":
            a = 0
        elif kind == "fixed":
            a = 2 if o[0] >= 0.5 else 0
        else:
            a = (
                4
                if env.status == 2 and mask[4]
                else (
                    3
                    if o[4] > 0.6 and mask[3]
                    else (
                        2
                        if env.status in (1, 2) and mask[2]
                        else int(env.status > 0 and mask[1])
                    )
                )
            )
        return a, mask, 0.0, 0.0, bound
    actor, critic = model
    v = torch.from_numpy(o)
    dist = Categorical(logits=actor(v).masked_fill(~torch.from_numpy(mask), -torch.inf))
    a = dist.probs.argmax() if greedy else dist.sample()
    return a.item(), mask, dist.log_prob(a).item(), critic(v).item(), bound


def advantages(r, done, v, last, c):
    a = np.zeros(len(r), "f")
    run = 0
    for i in reversed(range(len(r))):
        gate = (1 - done[i]) * c["gamma"]
        delta = r[i] + gate * last - v[i]
        run = delta + gate * c["gae"] * run
        a[i] = run
        last = v[i]
    return a


def evaluate(env, kind, safety, model, seed):
    env.reset(seed=seed)
    log = []
    start = env.on
    confirm = resp = eff = None
    run = 0
    for i in range(env.c["episode"]):
        t = time.perf_counter()
        a, _, _, _, bound = choose(env, safety, kind, model, True)
        ms = 1000 * (time.perf_counter() - t)
        _, _, _, _, info = env.step(a)
        info.update(t=i, action_ms=ms, bound=bound[a - 2] if a >= 2 else np.nan)
        log.append(info)
        if env.active[i] and confirm is None and info["state"] == 2:
            confirm = i
        if confirm is not None and resp is None and a >= 2:
            resp = i - confirm
        if env.active[i] and info["AS"] >= 0.5 and (run or a >= 2):
            run += 1
        else:
            run = 0
        if run >= 3 and eff is None:
            eff = i - 2 - start
    d = pd.DataFrame(log)
    z = d[d.action >= 2]
    cost = 1 - z.LP
    rec = dict(
        policy=kind,
        scenario=seed,
        family=env.family,
        AS=(
            1 - d.admitted_attack.sum() / d.offered_attack.sum()
            if d.offered_attack.sum()
            else 0
        ),
        LP=d.admitted_benign.sum() / d.offered_benign.sum(),
        BSD=env.served / max(1, env.offered),
        P95=env.p95(),
        availability=1 - d.SV.mean(),
        reward=d.reward.mean(),
        switches=d.switched.sum(),
        response=resp,
        effective=eff,
        confirmed=confirm is not None,
        censored=eff if eff is not None else len(d) - start,
        delay=d.delay.mean(),
        throughput=d.throughput.mean(),
        drops=d["drop"].sum(),
        overhead=d.cost.mean(),
        intervention_s=int(((d.action >= 2) | (d.blocked > 0)).sum()),
        active_block_s=int((d.blocked > 0).sum()),
        false_starts=int(
            ((d.action >= 2) & ~env.active & d.switched.astype(bool)).sum()
        ),
        unnecessary_per_h=3600
        * ((d.action >= 2) & ~env.active & d.switched.astype(bool)).sum()
        / max(1, (~env.active).sum()),
        coverage=(cost <= z["bound"]).mean(),
        exceed=(cost > env.c["budget"]).mean(),
        severity=(cost - env.c["budget"]).clip(lower=0).mean(),
        action_ms=d.action_ms.mean(),
        action_p95=d.action_ms.quantile(0.95),
    )
    return rec, d


def train(env, val, safety, kind, c, path, resume):
    torch.manual_seed(c["seed"])
    actor = mlp(8, 128, 64, 5)
    critic = mlp(8, 128, 64, 1)
    model = (actor, critic)
    params = list(actor.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=c["policy_lr"])
    file = path / (kind + ".pt")
    progress = path / (kind + "-progress.pt")
    total = 0
    dual = 0.0
    history = []
    best = -np.inf
    index = 0
    end = True
    if resume and progress.exists():
        ck = torch.load(progress, weights_only=True)
        actor.load_state_dict(ck["a"])
        critic.load_state_dict(ck["v"])
        opt.load_state_dict(ck["opt"])
        total, dual, history, best, index = ck["state"]
        torch.set_rng_state(ck["rng"])
        if ck["actions"]:
            env.reset(seed=ck["scenario"])
            for act in ck["actions"]:
                _, _, end, _, _ = env.step(act)
            actions = ck["actions"]
            scenario = ck["scenario"]
    while total < c["steps"]:
        batch = []
        for _ in range(min(c["rollout"], c["steps"] - total)):
            if end:
                scenario = c["seed"] * 100000 + index % c["train_scenarios"]
                env.reset(seed=scenario)
                index += 1
                actions = []
            o = env.obs
            a, mask, lp, v, _ = choose(env, safety, kind, model)
            actions.append(a)
            nxt, r, end, _, info = env.step(a)
            cost = 1 - info["LP"]
            batch.append(
                (o, a, mask, lp, v, r - dual * (cost - c["budget"]), end, cost)
            )
        x, act, mask, lp, v, r, done, cost = map(np.asarray, zip(*batch))
        last = 0 if end else critic(torch.from_numpy(nxt)).item()
        adv = advantages(r, done, v, last, c)
        target = torch.tensor(adv + v, dtype=torch.float32)
        x, act, mask, lp, adv = map(
            torch.as_tensor,
            (x, act, mask, lp.astype("f"), (adv - adv.mean()) / (adv.std() + 1e-8)),
        )
        for _ in range(c["updates"]):
            for j in torch.randperm(len(x)).split(c["mini"]):
                dist = Categorical(logits=actor(x[j]).masked_fill(~mask[j], -torch.inf))
                ratio = (dist.log_prob(act[j]) - lp[j]).exp()
                obj = torch.minimum(
                    ratio * adv[j], ratio.clamp(1 - c["clip"], 1 + c["clip"]) * adv[j]
                )
                loss = (
                    -obj.mean()
                    + 0.5 * (critic(x[j]).flatten() - target[j]).square().mean()
                    - 0.01 * dist.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        if kind == "Lagrangian":
            dual = float(max(0, dual + 0.5 * (cost.mean() - c["budget"])))
        total += len(batch)
        history.append([total, float(r.mean()), dual])
        if (
            total == c["steps"]
            or len(history) % max(1, c["steps"] // c["rollout"] // 5) == 0
        ):
            val_score = float(
                np.mean(
                    [
                        evaluate(
                            val, kind, safety, model, c["seed"] * 100000 + 40000 + i
                        )[0]["reward"]
                        for i in range(c["val_scenarios"])
                    ]
                )
            )
            if val_score > best:
                best = val_score
                torch.save([a.state_dict() for a in model], file)
            torch.save(
                dict(
                    a=actor.state_dict(),
                    v=critic.state_dict(),
                    opt=opt.state_dict(),
                    state=[total, dual, history, best, index],
                    rng=torch.get_rng_state(),
                    actions=[] if end else actions,
                    scenario=scenario,
                ),
                progress,
            )
    pd.DataFrame(history, columns=["steps", "reward", "dual"]).to_csv(
        path / (kind + ".csv"), index=False
    )
    for net, st in zip(model, torch.load(file, weights_only=True)):
        net.load_state_dict(st)
        net.eval()
    return model

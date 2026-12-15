"""AutoMitigate-LDDoS experiment driver."""

import argparse, json, random, hashlib, time, platform
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from src import data, detector, policy, simulation, metrics, figures, runtime
from src.baselines import benchmarks


def write(file, obj):
    file.write_text(json.dumps(obj, indent=2, default=str))


def run_policy(d, c, path, resume, extended):
    torch.set_num_threads(1)
    torch.manual_seed(c["seed"])

    def env(part, **kw):
        return simulation.Service(simulation.profiles(d, part), dict(c, **kw))

    tr = env("train")
    val = env("select")
    safety = policy.collateral(tr, env("cal"), c, path, resume)
    results = []
    sensitivity = []

    def test(kind, net, e, rows, setting=None):
        for i in range(c["episodes"]):
            rec, trace = policy.evaluate(
                e, kind, safety, net, c["seed"] * 100000 + 60000 + i
            )
            if setting:
                rec["setting"] = setting
            rows.append(rec)
            if i == 0 and kind == "UC-PPO" and not setting:
                trace.to_csv(path / "trace.csv", index=False)

    for name in ["none", "fixed", "rule", "safe-rule", "PPO", "Lagrangian", "UC-PPO"]:
        print("  Policy", name, flush=True)
        net = (
            policy.train(tr, val, safety, name, c, path, resume)
            if name in ["PPO", "Lagrangian", "UC-PPO"]
            else None
        )
        test(name, net, env("test"), results)
    report = pd.DataFrame(results)
    report.to_csv(path / "mitigation.csv", index=False)
    report.groupby("policy")[
        [
            "AS",
            "LP",
            "BSD",
            "P95",
            "availability",
            "response",
            "effective",
            "censored",
            "coverage",
            "exceed",
            "action_ms",
        ]
    ].agg(["mean", "median", "std", "count"]).to_csv(path / "episode_summary.csv")
    for name, options in {
        "default": {},
        "attack-free": dict(free=True),
        "shift": dict(demand=1.25),
        "bursts": dict(bursts=True),
        "capacity": dict(capacity=960),
        "buffer": dict(buffer=3000),
        "connections": dict(connections=768),
        "delay": dict(delay_ms=250),
        "holding": dict(holding=1.5),
        "intensity": dict(intensity=1.4),
        "budget": dict(budget=0.025),
        "coupling": dict(chi=0.3),
    }.items():
        if not extended and name not in ["default", "attack-free", "shift"]:
            continue
        test("UC-PPO", net, env("test", **options), sensitivity, name)
    pd.DataFrame(sensitivity).to_csv(path / "sensitivity.csv", index=False)
    if extended:
        rows = []
        for name, options in {
            "no_uncertainty": dict(mask=False),
            "no_bound": dict(bound=False),
            "no_conformal": dict(conformal=False),
            "no_recovery": dict(recovery=False),
            "no_preservation": dict(lp=0.0),
        }.items():
            folder = path / name
            folder.mkdir(exist_ok=True)
            model = policy.train(
                env("train", **options),
                env("select", **options),
                safety,
                "UC-PPO",
                c,
                folder,
                resume,
            )
            test("UC-PPO", model, env("test", **options), rows, name)
        pd.DataFrame(rows).to_csv(path / "policy_ablation.csv", index=False)


def execute(args, c, root, run):
    start = time.perf_counter()
    seed = c["seed"]
    run.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(args.threads)
    if args.stage == "plots":
        figures.plots(run, args.dpi)
        return
    if args.stage == "policy":
        c = json.loads((run / "config.json").read_text())
        if not c["temporal"]:
            raise ValueError("Policy requires temporal evidence")
        c["thresholds"] = json.loads((run / "calibration.json").read_text())[
            "thresholds"
        ]
        run_policy(
            pd.read_csv(run / "predictions.csv"), c, run, args.resume, args.extended
        )
        return
    for count, (temp, x, m, prep) in enumerate(data.prepare(c, root, run, seed)):
        folder = run if count == 0 else run / "pointwise"
        folder.mkdir(exist_ok=True)
        c = dict(c, temporal=temp)
        x = np.ascontiguousarray(x)
        fingerprint = hashlib.sha256(x.data)
        fingerprint.update(pd.util.hash_pandas_object(m).values.tobytes())
        c["data_hash"] = fingerprint.hexdigest()
        prior = folder / "config.json"
        if args.resume and prior.exists() and json.loads(prior.read_text()) != c:
            raise ValueError(
                "Resume configuration or data changed. Choose a fresh --out."
            )
        write(prior, c)
        write(folder / "preprocess.json", prep)
        print(
            "Temporal" if temp else "Pointwise (simulation disabled)",
            folder,
            x.shape,
            flush=True,
        )
        m.groupby(["split", "family", "rate"]).size().to_csv(
            folder / "distribution.csv"
        )
        if args.stage == "audit":
            continue
        d, comp, params = detector.ensemble(x, m, c, folder, temp, args.resume)
        d.to_csv(folder / "predictions.csv", index=False)
        curves = []
        for part, g in d[d.split.isin(["test", "external"])].groupby("split"):
            coverage, risk = metrics.risk_curve(g)
            curves.append(
                pd.DataFrame(dict(dataset=part, coverage=coverage, risk=risk))
            )
        pd.concat(curves).to_csv(folder / "risk_coverage.csv", index=False)
        name = "PA-TDAE" if temp else "Pointwise"
        rows = metrics.summarize(name, d)
        for variant in ["single", "no_latent", "reconstruction", "uncalibrated"] + (
            ["no_persistence"] if temp else []
        ):
            v, _ = detector.score(comp, m, c, temp, variant)
            rows.extend(metrics.summarize(variant, v))
        if not args.skip_baselines:
            for label, v in benchmarks(x, m, c):
                rows.extend(metrics.summarize(label, v))
        if temp and args.extended:
            for label, settings in [
                ("no_attention", {"attention": False}),
                ("no_CV", {"cv": False}),
                ("latent16", {"latent": 16}),
                ("window16", {"window": 16}),
            ]:
                sub = folder / label
                sub.mkdir(exist_ok=True)
                cfg = dict(c, **settings)
                xx, mm = x, m
                if label in ("no_CV", "window16"):
                    _, xx, mm, pp = next(data.prepare(cfg, root, sub, seed))
                    write(sub / "preprocess.json", pp)
                else:
                    write(sub / "preprocess.json", prep)
                write(sub / "config.json", cfg)
                v, _, _ = detector.ensemble(xx, mm, cfg, sub, True, args.resume)
                rows.extend(metrics.summarize(label, v))
        pd.DataFrame(rows).to_csv(folder / "detection.csv", index=False)
        times = runtime.benchmark(folder, x, m, c)
        if args.stage == "all" and temp:
            run_policy(
                d,
                dict(c, thresholds=params["thresholds"]),
                folder,
                args.resume,
                args.extended,
            )
        if not args.no_plots:
            figures.plots(folder, args.dpi)
        write(
            folder / "run.json",
            dict(
                **times,
                seconds=time.perf_counter() - start,
                torch=torch.__version__,
                python=platform.python_version(),
                device=c["device"],
                source="generated fixture" if args.mode == "demo" else "local CSV",
                peak_gpu_bytes=(
                    torch.cuda.max_memory_allocated() if c["device"] == "cuda" else 0
                ),
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["demo", "quick", "full"], default="demo")
    p.add_argument(
        "--stage",
        choices=["all", "audit", "detector", "policy", "plots", "stats"],
        default="all",
    )
    p.add_argument("--config", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--seeds", type=int, nargs="+")
    for flag in [
        "extended",
        "resume",
        "no-plots",
        "skip-baselines",
        "pointwise",
        "both",
        "tune",
    ]:
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    c = yaml.safe_load(Path("configs/default.yaml").read_text())
    c.update(c.get(args.mode, {}))
    if args.config:
        c.update(yaml.safe_load(args.config.read_text()) or {})
    for k in ("pointwise", "both", "tune"):
        c[k] = getattr(args, k) or c.get(k, False)
    c["device"] = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    c["mode"] = args.mode
    if args.mode == "quick" and not c.get("max_per_session"):
        c["max_per_session"] = 20000
    if not 1 <= c["members"] or c["window"] <= 0 or c["stride"] <= 0:
        p.error("Invalid detector dimensions")
    root = args.data
    out = args.out or Path("results") / args.mode
    if args.mode == "demo":
        root = Path("data/sample")
        c["verified_time"] = True
        for part in ["primary", "external"]:
            if not (root / part / "fixture.csv").exists():
                data.sample(root / part, part == "external")
    elif root.resolve() == Path("data/sample").resolve():
        p.error("Use demo for generated fixtures")
    if (
        args.mode == "full"
        and not (root / "external").is_dir()
        and args.stage in ["all", "detector"]
    ):
        p.error("Full evaluation requires external/ CSV files")
    seeds = args.seeds or (c["seeds"] if args.mode == "full" else c["seeds"][:1])
    if len(set(seeds)) != len(seeds):
        p.error("Duplicate seeds")
    dirs = [(s, out / str(s)) for s in seeds]
    for seed, run in dirs:
        if args.stage != "stats":
            if (
                args.stage in ("all", "detector", "audit")
                and (run / "config.json").exists()
                and not args.resume
            ):
                p.error(f"{run} exists. Use --resume or a different --out.")
            execute(args, dict(c, seed=seed), root, run)
    if args.stage != "audit":
        if any((d / "pointwise" / "detection.csv").exists() for _, d in dirs):
            pw = out / "pointwise"
            pw.mkdir(exist_ok=True)
            metrics.summary(pw, [(s, d / "pointwise") for s, d in dirs])
        metrics.summary(out, dirs)
        if not args.no_plots and (out / "summary.csv").exists():
            figures.intervals(out, args.dpi)
    print("Finished:", out)


if __name__ == "__main__":
    main()

"""Vector PDFs and high-resolution PNGs from saved measurements."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay
from sklearn.decomposition import PCA
from .metrics import reliability, risk_curve


def plots(path, dpi):
    out = path / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.prop_cycle": plt.cycler(
                color=["#125979", "#c04e32", "#16826d", "#935091", "#e79b28", "#496293"]
            ),
        }
    )

    def fig():
        return plt.subplots(figsize=(5.3, 3.3), layout="constrained")[1]

    def save(name, ax, x, y):
        ax.set(xlabel=x, ylabel=y)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=7, frameon=False)
        for ext in ["pdf", "png"]:
            ax.figure.savefig(out / (name + "." + ext), dpi=dpi)
        plt.close(ax.figure)

    def bars(name, d, cols, label):
        ax = fig()
        d[cols].plot.barh(ax=ax)
        ax.tick_params(axis="y", labelsize=7)
        save(name, ax, label, "Method")

    if (path / "predictions.csv").exists():
        d = pd.read_csv(path / "predictions.csv")
        g = d[d.split == "test"]
        idx = g.index
        ax = fig()
        d.groupby(["split", "y"]).size().unstack().rename(
            columns={0: "Benign", 1: "Attack"}
        ).plot.bar(ax=ax, rot=20)
        save("01_distribution", ax, "Partition", "Observations")
        ax = fig()
        loss = pd.read_csv(path / "loss.csv").groupby("epoch").mean()
        ax.plot(loss.train, label="Training")
        ax.plot(loss.validation, label="Validation")
        save("02_loss", ax, "Epoch", "Mean squared error")
        ax = fig()
        e = np.load(path / "components.npy")[:, :, 0].mean(0)[idx]
        for k, label in enumerate(["Benign", "Attack"]):
            ax.hist(e[g.y == k], bins=20, alpha=0.65, label=label)
        save("03_reconstruction", ax, "Normalized reconstruction error", "Count")
        ax = fig()
        v = PCA(2).fit_transform(np.load(path / "embedding.npy")[idx])
        ax.scatter(*v.T, c=g.y, cmap="coolwarm", s=7, alpha=0.55)
        save("04_latent", ax, "Principal component 1", "Principal component 2")
        ax = fig()
        ConfusionMatrixDisplay.from_predictions(
            g.y,
            g.pred,
            display_labels=["Benign", "Attack"],
            cmap="Blues",
            ax=ax,
            colorbar=False,
        )
        save("05_confusion", ax, "Prediction", "Reference")
        for n in [6, 7, 8, 9]:
            ax = fig()
            for name, h in d[d.split.isin(["test", "external"])].groupby("split"):
                if h.y.nunique() < 2:
                    continue
                if n == 6:
                    x, y, _ = roc_curve(h.y, h.p)
                    labels = ("False positive rate", "True positive rate")
                if n == 7:
                    y, x, _ = precision_recall_curve(h.y, h.p)
                    labels = ("Recall", "Precision")
                if n == 8:
                    x, y, _ = reliability(h.y.values, h.p.values).T
                    labels = ("Mean predicted probability", "Observed frequency")
                if n == 9:
                    x, y = risk_curve(h)
                    labels = ("Coverage", "Selective error")
                ax.plot(x, y, label=name, marker="." if n >= 8 else None)
            if n in [6, 8]:
                ax.plot([0, 1], [0, 1], "--", color="gray")
            save(f"0{n}_diagnostic", ax, *labels)
        results = pd.read_csv(path / "detection.csv")
        a = results[results.subset == "all"].pivot(
            index="model", columns="dataset", values="F1"
        )
        bars("10_transfer", a, list(a), "F1")
        b = results[(results.subset == "all") & (results.dataset == "test")].set_index(
            "model"
        )
        bars(
            "15_components",
            b.loc[
                b.index.str.contains("no_|single|uncalibrated|PA-TDAE|reconstruction")
                | b.index.str.startswith("Pointwise")
            ],
            ["F1", "ECE"],
            "Score",
        )
        ax = fig()
        z = pd.read_csv(path / "timing.csv")
        ax.hist(z.ms, bins=15)
        save("17_inference", ax, "Wall time per input (ms)", "Count")
    if (path / "mitigation.csv").exists():
        ax = fig()
        for name in ["UC-PPO", "PPO", "Lagrangian"]:
            if (path / (name + ".csv")).exists():
                a = pd.read_csv(path / (name + ".csv"))
                ax.plot(a.steps, a.reward, label=name)
        save("11_rewards", ax, "Transitions", "Mean rollout reward")
        a = (
            pd.read_csv(path / "mitigation.csv")
            .groupby("policy")
            .mean(numeric_only=True)
        )
        bars("12_mitigation", a, ["AS", "LP", "BSD"], "Fraction")
        z = pd.read_csv(path / "trace.csv")
        ax = fig()
        ax.plot(z.t, z.delay, label="Delay")
        other = ax.twinx()
        other.plot(z.t, z.queue, color="#c04e32")
        other.set_ylabel("Queued workload", color="#c04e32")
        save("13_service", ax, "Time (s)", "Estimated delay (ms)")
        ax = fig()
        ax.plot(z.t, 1 - z.LP, label="Loss")
        ax.scatter(z.t, z["bound"], s=8, label="Upper bound")
        save("14_collateral", ax, "Time (s)", "Fraction")
    if (path / "sensitivity.csv").exists():
        bars(
            "16_sensitivity",
            pd.read_csv(path / "sensitivity.csv")
            .groupby("setting")
            .mean(numeric_only=True),
            ["AS", "LP", "BSD"],
            "Fraction",
        )


def intervals(root, dpi):
    frame = pd.read_csv(root / "summary.csv")
    z = frame[(frame.metric == "F1") & (frame.n > 1)]
    if z.empty:
        return
    f, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.errorbar(z["mean"], z.method, xerr=z.upper - z["mean"], fmt="o", capsize=3)
    ax.set_xlabel("F1 with 95% confidence interval")
    for ext in ["pdf", "png"]:
        f.savefig(root / ("18_intervals." + ext), dpi=dpi)
    plt.close(f)

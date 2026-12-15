"""Per-run summaries and paired exact inference. Zero differences are discarded."""

import numpy as np, pandas as pd
from scipy.stats import t, rankdata
from sklearn import metrics as sk


def reliability(y, p):
    b = np.minimum((p * 15).astype(int), 14)
    return np.array(
        [(p[b == k].mean(), y[b == k].mean(), (b == k).mean()) for k in np.unique(b)]
    )


def detection(d):
    y = d.y.values
    p = d.p.values
    pred = d.pred.values
    tn, fp, fn, tp = sk.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    a, b, w = reliability(y, p).T
    out = dict(
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
        precision=sk.precision_score(y, pred, zero_division=0),
        recall=sk.recall_score(y, pred, zero_division=0),
        F1=sk.f1_score(y, pred, zero_division=0),
        FPR=fp / max(1, fp + tn),
        accuracy=(pred == y).mean(),
        ECE=np.dot(abs(a - b), w),
        Brier=np.mean((p - y) ** 2),
    )
    if len(set(y)) == 2:
        out.update(
            BA=sk.balanced_accuracy_score(y, pred),
            PR_AUC=sk.average_precision_score(y, p),
            ROC_AUC=sk.roc_auc_score(y, p),
        )
    if "state" in d and d.end.notna().all():
        delays = []
        miss = 0
        for _, g in d.groupby("session"):
            onset = g.onset.iloc[0]
            if np.isnan(onset) or g.y.max() == 0:
                continue
            hit = g[(g.end > onset) & (g.state == 2) & (g.y == 1)]
            if len(hit):
                delays.append(hit.end.min() - onset)
            else:
                miss += 1
        out.update(
            detected=len(delays),
            missed=miss,
            delay=np.mean(delays) if delays else np.nan,
            delay_sd=np.std(delays, ddof=1) if len(delays) > 1 else np.nan,
        )
    return out


def summarize(name, d):
    rows = []
    for part in ["test", "external"]:
        g = d[d.split == part]
        if g.empty:
            continue

        def add(label, df):
            rows.append(dict(model=name, dataset=part, subset=label, **detection(df)))

        add("all", g)
        for y, cls in g.groupby("y"):
            a, b, w = reliability(cls.y.values, cls.p.values).T
            rows.append(
                dict(
                    model=name,
                    dataset=part,
                    subset="class_" + str(y),
                    ECE=np.dot(abs(a - b), w),
                    Brier=np.mean((cls.p - cls.y) ** 2),
                )
            )
        for fam in sorted(set(g.family) - {"benign"}):
            add("family_" + fam, g[(g.family == fam) | (g.y == 0)])
        if part == "external":
            for rate, v in g.groupby("rate"):
                add("rate_" + str(rate), v)
    return rows


def risk_curve(g):
    z = g.sort_values("u")
    n = np.arange(1, len(z) + 1)
    error = (z.pred != z.y).cumsum().values / n
    last = ~z.u.duplicated(keep="last").values
    return n[last] / len(z), error[last]


def exact(delta):
    x = np.round(np.asarray(delta), 12)
    x = x[x != 0]
    w = rankdata(abs(x))
    pos = w[x > 0].sum()
    neg = w.sum() - pos
    sums = np.zeros(1)
    for a in w:
        sums = np.r_[sums, sums + a]
    return (
        min(pos, neg),
        np.mean(abs(sums - w.sum() / 2) >= abs(pos - w.sum() / 2)),
        (pos - neg) / w.sum() if len(w) else 0.0,
    )


def holm(p):
    order = np.argsort(p)
    out = np.zeros(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return out


def summary(root, dirs):
    rows = []
    tests = []
    for file, model, ref, metrics in [
        (
            "detection.csv",
            "model",
            "PA-TDAE",
            [
                "F1",
                "degradation",
                "PR_AUC",
                "ECE",
                "Brier",
                "FPR",
                "recall",
                "precision",
                "BA",
                "ROC_AUC",
            ],
        ),
        (
            "mitigation.csv",
            "policy",
            "UC-PPO",
            [
                "AS",
                "LP",
                "P95",
                "BSD",
                "availability",
                "response",
                "effective",
                "exceed",
            ],
        ),
    ]:
        runs = []
        for seed, p in dirs:
            if not (p / file).exists():
                continue
            a = pd.read_csv(p / file)
            if model == "model":
                z = a[a.subset == "all"].pivot(
                    index=model, columns="dataset", values="F1"
                )
                a = a[(a.subset == "all") & (a.dataset == "test")].set_index(model)
                if "external" in z:
                    a["degradation"] = z.test - z.external
            else:
                a = a.groupby(model).mean(numeric_only=True)
            runs.append(a.assign(seed=seed))
        if not runs:
            continue
        frame = pd.concat(runs).reset_index()
        for key in metrics:
            if key not in frame:
                continue
            table = frame.pivot(index="seed", columns=model, values=key)
            if ref not in table:
                ref = "Pointwise"
            family = []
            for name in table:

                def stats(x):
                    n = len(x)
                    sd = x.std()
                    m = x.mean()
                    half = t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
                    return dict(n=n, mean=m, sd=sd, lower=m - half, upper=m + half)

                rows.append(
                    dict(
                        method=name,
                        metric=key,
                        **stats(table[name].reindex([s for s, _ in dirs[:5]]).dropna())
                    )
                )
                if name == ref or key not in ("F1", "degradation", "AS", "LP", "P95"):
                    continue
                delta = (table[ref] - table[name]).dropna()
                if len(delta) != 10:
                    continue
                w, p, r = exact(delta)
                family.append(
                    dict(
                        reference=ref,
                        baseline=name,
                        metric=key,
                        W=w,
                        p=p,
                        rrb=r,
                        **stats(delta)
                    )
                )
            if family:
                for row, h in zip(family, holm([r["p"] for r in family])):
                    row["p_holm"] = h
                    tests.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
    if tests:
        pd.DataFrame(tests).to_csv(root / "paired.csv", index=False)

"""Data contracts. A recording is split before imputation or windowing."""

from pathlib import Path
import re, json, hashlib
import numpy as np
import pandas as pd

F = "Flow Duration|Total Fwd Packets|Total Bwd Packets|Total Length of Fwd Packets|Total Length of Bwd Packets|Fwd Packet Length Mean|Bwd Packet Length Mean|Flow Bytes/s|Flow Packets/s|Flow IAT Mean|Flow IAT Std|Flow IAT Max|Flow IAT Min|Fwd IAT Mean|Bwd IAT Mean|SYN Flag Count|ACK Flag Count|FIN Flag Count|PSH Flag Count|Average Packet Size|Init Win Bytes Forward|Active Mean|Idle Mean".split(
    "|"
)
families = ["http", "syn", "udp", "slowloris"]
parts = ["train", "select", "cal", "threshold", "test"]


def key(s):
    return re.sub("[^a-z0-9]", "", str(s).lower())


aliases = {
    key(f): f for f in F + ["timestamp", "session", "label", "split", "source", "rate"]
}
for i, a in enumerate(
    [
        "",
        "Tot Fwd Pkts",
        "Tot Bwd Pkts",
        "TotLen Fwd Pkts",
        "TotLen Bwd Pkts",
        "Fwd Pkt Len Mean",
        "Bwd Pkt Len Mean",
        "Flow Byts/s",
        "Flow Pkts/s",
        "",
        "",
        "",
        "",
        "",
        "",
        "SYN Flag Cnt",
        "ACK Flag Cnt",
        "FIN Flag Cnt",
        "PSH Flag Cnt",
        "Pkt Size Avg",
        "Init Fwd Win Byts",
    ]
):
    if a:
        aliases[key(a)] = F[i]
aliases.update(
    {
        "srcip": "source",
        "sourceip": "source",
        "captureid": "session",
        "class": "label",
        "attack": "label",
        "initwinbytesfwd": F[20],
    }
)


def sample(root, external=False):
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(321 + external)
    rows = []
    for split, count in (
        [("external", 4)] if external else list(zip(parts, [12, 4, 4, 4, 4]))
    ):
        for j in range(count):
            n = 256
            t = np.arange(n)
            y = (t >= 96) & (t < 208)
            x = rng.lognormal(2, 0.35, (n, len(F)))
            x[:, 0] *= 1e5
            x[y, 3 + j % 4 : 12] *= 2.2 if external else 3.8
            x[y, 16:19] += rng.normal(6, 1, (y.sum(), 3))
            df = pd.DataFrame(x.round(4), columns=F)
            df["session"] = split + str(j)
            df["timestamp"] = t * 0.25
            df["label"] = np.where(
                y,
                (["tcp", "udp", "icmp"][j % 3] if external else families[j % 4]),
                "benign",
            )
            df["split"] = split
            df["rate"] = "high" if external and j % 2 else "low"
            rows.append(df)
    pd.concat(rows).to_csv(root / "fixture.csv", index=False)


def read(root, c, external, out):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".csv")
    if not files:
        raise ValueError(f"No CSV inputs in {root}. See docs/data.md")
    tables = []
    manifest = []
    cols = c["features"] or F
    for p in files:
        with p.open("rb") as f:
            if b"<html" in f.read(512).lower():
                raise ValueError(f"{p} contains HTML")
            f.seek(0)
            h = hashlib.file_digest(f, "sha256").hexdigest()
        name = str(p.relative_to(root))
        d = pd.read_csv(p, low_memory=False, encoding_errors="replace")
        d = d.rename(
            columns=lambda a: c["rename"].get(a.strip(), aliases.get(key(a), a.strip()))
        )
        if d.columns.duplicated().any():
            raise ValueError(f"{name}: ambiguous columns")
        missing = sorted(set(cols) - set(d))
        manifest.append(
            dict(file=name, sha256=h, rows=len(d), missing=missing, columns=list(d))
        )
        (
            out / ("external_audit.json" if external else "primary_audit.json")
        ).write_text(json.dumps(manifest, indent=2))
        if missing:
            continue
        if "label" not in d:
            if external or not re.search("benign|slow", name, re.I):
                raise ValueError(f"{name}: supply label column")
            d["label"] = p.stem
        lab = d.label.astype(str).str.strip().replace(c["labels"]).map(key)
        if (
            lab.nunique() == 1
            and lab.iloc[0] in ("1", "10", "attack", "ddos", "malicious")
            and "slow" in key(p.stem)
        ):
            lab[:] = key(p.stem)
        if lab.isin(["nan", "none", ""]).any():
            raise ValueError("Missing labels")
        d["family"] = lab.replace(
            {
                r"^(benign|normal|legitimate|0|00)(traffic|csv)?$": "benign",
                r"^slowhttp.*": "http",
                r"^slowsyn.*": "syn",
                r"^slowudp.*": "udp",
                r"^slowloris.*": "slowloris",
            },
            regex=True,
        )
        d["y"] = (d.family != "benign").astype(int)
        for fam in [
            "slowhttp",
            "slowsyn",
            "slowudp",
            "slowloris",
            "tcp",
            "udp",
            "icmp",
        ]:
            if fam in key(name):
                d.loc[
                    d.family.isin(["1", "10", "attack", "ddos", "malicious"]), "family"
                ] = (fam.removeprefix("slow") if fam != "slowloris" else fam)
                break
        if "session" not in d:
            d["session"] = name
        if d.session.isna().any():
            raise ValueError("Missing session IDs")
        d["session"] = d.session.astype(str)
        if c.get("group_source"):
            if "source" not in d or d.source.isna().any():
                raise ValueError("Source metadata unavailable")
            d["source_key"] = d.source.astype(str)
        else:
            d["source_key"] = "all"
        if "rate" not in d:
            d["rate"] = "high" if "high" in name.lower() else "low"
        if "split" not in d:
            d["split"] = ""
        if external:
            d["split"] = "external"
        if "timestamp" in d and c["verified_time"]:
            t = d.timestamp
            d["time"] = (
                pd.to_numeric(t) * dict(s=1, ms=0.001, us=1e-6, ns=1e-9)[c["time_unit"]]
                if pd.api.types.is_numeric_dtype(t)
                else pd.to_datetime(
                    t, format=c["time_format"], utc=True, errors="raise"
                ).astype("int64")
                / 1e9
            )
            if t.isna().any():
                raise ValueError("Missing times")
        else:
            d["time"] = np.nan
        d[cols] = (
            d[cols]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        tables.append(
            d[cols + ["family", "y", "session", "time", "rate", "split", "source_key"]]
        )
    if len(tables) != len(files):
        raise ValueError(
            "Missing aligned features. Inspect audit JSON and set features explicitly."
        )
    if len(set(m["sha256"] for m in manifest)) != len(files):
        raise ValueError("Duplicate input files")
    result = pd.concat(tables, ignore_index=True)
    if result.time.notna().any() and result.time.isna().any():
        raise ValueError(
            "Inconsistent timestamp availability. Disable verified_time for this collection."
        )
    return result


def partition(d, c, seed):
    if d.split.eq("").all():
        if c["allow_blocks"]:
            # Explicit exploratory fallback. No window crosses a block boundary.
            d = d.sort_values(["session", "time"], kind="stable").copy()
            g = d.groupby("session")
            fraction = g.cumcount() / g.y.transform("size")
            d["split"] = np.array(parts)[
                np.searchsorted([0.70, 0.76, 0.805, 0.85], fraction, side="right")
            ]
            d["session"] = d.session + "@" + d.split
        else:
            groups = d.groupby("session").y.agg(["sum", "size"])
            if len(groups) < 5:
                raise ValueError(
                    "Provide >=5 independent groups or explicit split metadata"
                )
            rng = np.random.default_rng(seed)
            best = np.inf
            for _ in range(3000):
                k = rng.permutation(len(groups))
                num = np.maximum(
                    1,
                    np.round(np.array([0.06, 0.045, 0.045, 0.15]) * len(k)).astype(int),
                )
                if num.sum() >= len(k):
                    num[:] = 1
                z = np.empty(len(k), int)
                z[k] = np.repeat([1, 2, 3, 4, 0], list(num) + [len(k) - num.sum()])
                sizes = np.bincount(z, groups["size"])
                pos = np.bincount(z, groups["sum"])
                if (pos == sizes).any() or (pos == 0).any():
                    continue
                score = np.abs(
                    sizes / len(d) - [0.7, 0.06, 0.045, 0.045, 0.15]
                ).sum() + np.std(pos / sizes)
                if score < best:
                    best = score
                    mapping = dict(zip(groups.index, np.array(parts)[z]))
            if not np.isfinite(best):
                raise ValueError(
                    "Cannot isolate both classes across five splits. Supply independent sessions or use exploratory allow_blocks."
                )
            d["split"] = d.session.map(mapping)
    if set(d.split) != set(parts) or d.groupby("session").split.nunique().max() > 1:
        raise ValueError("Invalid partitions or capture overlap")
    return d


def windows(d, c, temporal, med):
    cols = c["features"] or F
    chunks = []
    meta = []
    w, s = c["window"], c["stride"]
    for (session, source), g in d.groupby(["session", "source_key"], sort=False):
        if c.get("group_source"):
            session = hashlib.sha256(str((session, source)).encode()).hexdigest()
        if temporal:
            g = g.sort_values("time", kind="stable")
        x = g[cols].fillna(med)
        dur = x[F[0]].values * c["units_to_s"]
        pack = x[F[1]].values + x[F[2]].values
        work = np.clip(0.02 * pack + 0.5 * dur, 0.05, 20)
        if not temporal:
            chunks.append(x.to_numpy("f")[:, None, :])
            m = g[["session", "family", "rate", "y", "split"]].copy()
            m["session"] = session
            m["end"] = m["onset"] = np.nan
            m["work"] = work
            meta.append(m)
            continue
        bins = np.floor((g.time - g.time.min()) * 4 + 1e-6).astype("int64").to_numpy()
        if bins.max() > 5000000:
            raise ValueError("Check timestamp units or split long capture")
        ix = np.arange(bins.max() + 1)
        a = x.groupby(bins).mean().reindex(ix).fillna(0).values
        counts = np.bincount(bins)
        load = np.bincount(bins, work)
        y = np.bincount(bins, g.y)
        fam = g.loc[g.y == 1, "family"]
        fb = bins[g.y.values == 1]
        onset = fb.min() / 4 if len(fb) else np.nan
        if len(a) < w:
            continue
        v = np.lib.stride_tricks.sliding_window_view(a, w, axis=0)[::s].transpose(
            0, 2, 1
        )
        if c["cv"]:
            r = np.lib.stride_tricks.sliding_window_view(counts, w)[::s]
            cv = r.std(1) / (r.mean(1) + 1e-9)
            v = np.concatenate(
                [v, np.broadcast_to(cv[:, None, None], (*v.shape[:2], 1))], 2
            )
        chunks.append(v.astype("f"))
        rows = []
        for i in range(0, len(a) - w + 1, s):
            n = counts[i : i + w].sum()
            pos = y[i : i + w].sum()
            label = pos > 0 if c["label_rule"] == "any" else pos > n / 2
            family = fam.iloc[np.searchsorted(fb, i)] if label else "benign"
            rows.append(
                [
                    session,
                    family,
                    g.rate.iloc[0],
                    int(label),
                    g.split.iloc[0],
                    (i + w) / 4,
                    onset,
                    load[i : i + w].sum() / max(n, 1),
                    pos == 0,
                ]
            )
        meta.append(
            pd.DataFrame(
                rows, columns="session family rate y split end onset work clean".split()
            )
        )
    if not chunks:
        raise ValueError("No usable windows")
    m = pd.concat(meta, ignore_index=True)
    if not temporal:
        m["clean"] = m.y == 0
    return np.concatenate(chunks), m


def prepare(c, root, out, seed):
    d = partition(read(root / "primary", c, False, out), c, seed)
    ext = (
        read(root / "external", {**c, **c.get("external_schema", {})}, True, out)
        if (root / "external").is_dir()
        else None
    )
    if c.get("max_per_session"):

        def limit(frame):
            return (
                frame.sort_values(["session", "time"], kind="stable")
                .groupby(["session", "family"], sort=False)
                .head(c["max_per_session"])
            )

        if d.time.isna().all():
            d = limit(d)
        if ext is not None and ext.time.isna().all():
            ext = limit(ext)
    if ext is not None:
        hashes = lambda name: {
            a["sha256"] for a in json.loads((out / (name + "_audit.json")).read_text())
        }
        if hashes("primary") & hashes("external"):
            raise ValueError("External file also in primary")
    d.groupby(["session", "split", "family"]).size().to_csv(out / "partitions.csv")
    for label, frame in [("primary", d), ("external", ext)]:
        if frame is not None:
            num = frame[c["features"] or F]
            pd.DataFrame(dict(missing=num.isna().sum(), unique=num.nunique())).to_csv(
                out / (label + "_features.csv")
            )
    cols = c["features"] or F
    if not set(F[:3]) <= set(cols) or not set(cols) <= set(F):
        raise ValueError(
            "features must use canonical names and include duration and both packet totals"
        )
    if c["label_rule"] not in ("any", "majority"):
        raise ValueError("Invalid label_rule")
    med = d.loc[(d.split == "train") & (d.y == 0), cols].median()
    if med.isna().any():
        raise ValueError("Missing benign training feature")
    temp = d.time.notna().all() and not c.get("pointwise")
    modes = [bool(temp)]
    if temp and (c.get("both") or (ext is not None and ext.time.isna().any())):
        modes.append(False)
    for mode in modes:
        x, m = windows(d, c, mode, med)
        if ext is not None and (not mode or ext.time.notna().all()):
            xe, me = windows(ext, c, mode, med)
            x = np.concatenate([x, xe])
            m = pd.concat([m, me], ignore_index=True)
        idx = (m.split == "train") & m.clean
        if any(m[m.split == p].y.nunique() != 2 for p in parts) or not idx.any():
            raise ValueError(
                "Both classes and clean train windows required. Check label mapping and partitions."
            )
        q = np.percentile(x[idx], [25, 50, 75], axis=(0, 1))
        scale = q[2] - q[0]
        scale[scale < 1e-7] = 1
        x = np.clip((x - q[1]) / scale, -1e3, 1e3).astype("f")
        yield mode, x, m, dict(
            medians=med.to_dict(),
            center=q[1].tolist(),
            scale=scale.tolist(),
            features=cols,
        )

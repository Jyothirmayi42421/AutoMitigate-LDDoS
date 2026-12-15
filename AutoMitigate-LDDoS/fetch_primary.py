"""Download or verify the corrected Mendeley CSV release, DOI 10.17632/hgv6c8j7b7.1."""

import argparse, hashlib, json, urllib.request, shutil
from pathlib import Path


def check(p, h, n):
    if not p.is_file() or p.stat().st_size != n:
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == h


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verify", action="store_true")
    a.add_argument("--dest", type=Path, default=Path("data/raw/primary"))
    args = a.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, (url, h, n) in json.loads(Path("data/primary.json").read_text()).items():
        if not name.endswith(".csv"):
            continue
        p = args.dest / name
        tmp = p.with_suffix(".part")
        if not check(p, h, n):
            if args.verify or p.exists():
                raise SystemExit(f"Missing or invalid CSV: {p}")
            try:
                with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                    shutil.copyfileobj(r, f)
                if not check(tmp, h, n):
                    raise ValueError("Size or SHA-256 mismatch")
                tmp.replace(p)
            except (OSError, ValueError) as exc:
                raise SystemExit(
                    f"{exc}. Obtain CSVs from https://data.mendeley.com/datasets/hgv6c8j7b7/1 and run --verify."
                ) from exc
            finally:
                tmp.unlink(missing_ok=True)
        print("Verified", p)


if __name__ == "__main__":
    main()

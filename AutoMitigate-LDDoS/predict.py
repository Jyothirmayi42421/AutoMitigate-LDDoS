"""Offline re-scoring from a fitted detector and pre-aggregated raw features."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from src.runtime import Frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("example/checkpoint"))
    p.add_argument("--input", type=Path, default=Path("example/windows.npz"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    model = Frozen(args.checkpoint)
    with np.load(args.input, allow_pickle=False) as data:
        raw = data["windows"]
        sessions = data["sessions"]
        if len(raw) != len(sessions):
            raise ValueError("Need a session ID per window")
        last = None
        out = []
        for session, window in zip(sessions, raw):
            if last != session:
                model.reset()
                last = session
            out.append(dict(session=session, **model.predict(window)))
    d = pd.DataFrame(out)
    if args.output:
        d.to_csv(args.output, index=False)
    else:
        print(d.to_string(index=False))


if __name__ == "__main__":
    main()

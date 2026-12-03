#!/usr/bin/env python3
"""Compare runs on the cross-source holdout (``experiments/<run>/eval_holdout.json``).

Per holdout language (support > 0): recall and F1. Summary columns:
``bal`` = mean recall over holdout languages, ``mF1`` = mean F1 over them.
Per-source accuracy is printed below the table.

    .venv/bin/python scripts/holdout_report.py metric_donut_r6 metric_donut_r6_bg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def summarize(run: str) -> dict | None:
    """Holdout recall/F1 per language plus means; None if the run has no holdout eval."""
    p = EXPERIMENTS / run / "eval_holdout.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    pl = {k: v for k, v in m["per_language"].items() if v.get("support", 0) > 0}
    rec = {k: v["recall"] for k, v in pl.items()}
    f1 = {k: v["f1"] for k, v in pl.items()}
    return {
        "recall": rec,
        "f1": f1,
        "bal": sum(rec.values()) / max(len(rec), 1),
        "mF1": sum(f1.values()) / max(len(f1), 1),
        "per_source": m.get("per_source_acc", {}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args(argv)
    res = {r: summarize(r) for r in args.runs}
    langs = sorted({k for s in res.values() if s for k in s["recall"]})
    print("run".ljust(28) + "".join(k.rjust(6) for k in langs) + "   bal   mF1")
    for r, s in res.items():
        if s is None:
            print(r.ljust(28) + "  (no eval_holdout.json)")
            continue
        cells = "".join(f"{s['recall'].get(k, float('nan')):6.2f}" for k in langs)
        print(f"{r:28}{cells}  {s['bal']:.3f} {s['mF1']:.3f}")
    print()
    for r, s in res.items():
        if s:
            print(
                r,
                {
                    k: round(v["acc"] if isinstance(v, dict) else v, 3)
                    for k, v in sorted(s["per_source"].items())
                },
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

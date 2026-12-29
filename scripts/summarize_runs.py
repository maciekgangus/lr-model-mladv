"""Print a Markdown comparison table across all evaluated runs (for reports).

Reads ``experiments/<run>/eval_frozen.json`` and ``metrics.jsonl`` and prints a
single 1:1 comparison table ordered by generation (``v7A -> v11``).

    PYTHONPATH=src python scripts/summarize_runs.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_RUNS = [
    "v7A_line_cnn",
    "v7B_line_cnn_v2",
    "v8A_line_cnn_v2_chain",
    "v8B_line_cnn_v2_synth20",
    "v9A_line_cnn_v2_ctc",
    "v9B_line_cnn_v2_ctc_synth20",
    "v10A_line_cnn_v2_synth35_aug",
    "v10B_line_crnn_synth35_aug",
    "v11_line_rescrnn",
    "v12_line_rescrnn_v2",
    "v13_line_rescrnn_small_kd",
]


def _last_metric(run_dir: Path) -> dict:
    p = run_dir / "metrics.jsonl"
    if not p.exists():
        return {}
    lines = [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-dir", default="experiments")
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    a = ap.parse_args()
    exp = Path(a.exp_dir)

    print(
        "| Run | Eval | Ep | CTC | `unseen_archive` (clean) | `unseen_archive` (unseen) | "
        "`modern` (clean) | `known_source` (clean) | `all_seen` (clean) | "
        "`known_source` (unseen) | `unseen 3-way` | `gen. H` |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in a.runs:
        rd = exp / name
        ef = rd / "eval_frozen.json"
        if not ef.exists():
            continue
        d = json.loads(ef.read_text(encoding="utf-8"))
        m = _last_metric(rd)
        c = d["versions"]["clean"]
        u = d["versions"]["unseen"]
        u3 = c["unseen_few_shot"]
        gen = c["generalised_allshots"]
        print(
            f"| `{name}` | `{Path(d['eval']).name}` | {m.get('epoch', '-')}"
            f" | {m.get('ctc', '-')} | {c['unseen_archive']['macro']:.3f}"
            f" | {u['unseen_archive']['macro']:.3f} | {c['modern']['macro']:.3f}"
            f" | {c['known_source']['macro']:.3f} | {c['all_seen']['macro']:.3f}"
            f" | {u['known_source']['macro']:.3f}"
            f" | {u3['acc']:.3f} ± {u3['std']:.3f} | {gen['harmonic']:.3f} |"
        )


if __name__ == "__main__":
    main()

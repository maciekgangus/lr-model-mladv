Handwriting Language Identification Report (v1 to v13)
======================================================

Contents:
- report_v1_v13.ipynb  - executable Jupyter Notebook with a chronological
                         analysis of all 18 models (v1 to v13), inline
                         architecture diffs, learning curves, error forensics,
                         knowledge distillation (v12 -> v13), a critical review
                         of metric learning on held-out languages (nl, uk, th),
                         confusion matrix, GPU/CPU inference benchmarks for all
                         7 architecture variants, and dataset appendix.
- report_data/         - all lightweight inputs required to run the notebook
                         offline:
                           * runs/experiments/  (metrics.jsonl, eval_frozen.json,
                             config.json for all 18 models on data/eval_v3)
                           * models/            (full PyTorch model definitions:
                             baseline_cnn.py, line_cnn.py, metric.py, build.py)
                           * extra_stats.json & eval_showcase.png

How to run:
1. Unzip the archive into any directory.
2. Required Python packages:
   pip install jupyter numpy pandas matplotlib pillow
3. Open and run:
   jupyter lab report_v1_v13.ipynb
   Then select Kernel -> Restart & Run All (~10 seconds on CPU, no GPU needed).

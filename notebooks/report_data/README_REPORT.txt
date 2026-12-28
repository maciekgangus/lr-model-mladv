Handwriting Language Identification Report (v1 -> v12)
======================================================

Contents:
- report_v1_v12.ipynb  — executable Jupyter Notebook with a linear,
                         iteration-by-iteration analysis of all 17 models
                         (v1 -> v12), learning curves, error forensics,
                         a critical evaluation of metric learning on held-out
                         languages (nl, uk, th), confusion matrix, and
                         inference latency benchmarks.
- report_data/         — all lightweight inputs required to run the notebook
                         offline (metrics.jsonl, eval_frozen.json, config.json
                         for all 17 models evaluated 1:1 on data/eval_v3,
                         plus extra_stats.json and eval_showcase.png).

How to run:
1. Unzip the archive into any directory.
2. Required Python packages (standard data science stack):
   pip install jupyter numpy pandas matplotlib pillow
3. Open and run:
   jupyter lab report_v1_v12.ipynb
   Then select Kernel -> Restart & Run All (~10 seconds on CPU, no GPU needed).

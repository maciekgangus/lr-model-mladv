Sprawozdanie: Rozpoznawanie języka pisma odręcznego (v7A -> v12)
================================================================

Zawartość archiwum:
- report_v7_v12.ipynb  — wykonywalny Jupyter Notebook z kompletną analizą,
                         tabelami, krzywymi uczenia, macierzą pomyłek
                         i uzasadnieniem decyzji dla każdej generacji v7A -> v12.
- report_data/         — kompletne dane wejściowe (metrics.jsonl, eval_frozen.json,
                         config.json dla wszystkich 10 runów + extra_stats.json
                         oraz eval_showcase.png).

Jak uruchomić:
1. Rozpakuj archiwum do dowolnego folderu.
2. Wymagane pakiety Python (standardowy stack data science):
   pip install jupyter numpy pandas matplotlib pillow
3. Otwórz notebook:
   jupyter notebook report_v7_v12.ipynb
   i wybierz Kernel -> Restart & Run All (wykonuje się w ~5-10 sekund, bez GPU).

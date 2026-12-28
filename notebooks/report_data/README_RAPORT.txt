Sprawozdanie: Rozpoznawanie języka pisma odręcznego (v1 -> v12)
================================================================

Zawartość archiwum:
- sprawozdanie_v1_v12.ipynb — wykonywalny Jupyter Notebook z linearną
                              analizą wszystkich 17 modeli (v1 -> v12),
                              krzywymi uczenia, analizą błędów, krytyczną
                              oceną metric learningu (held-out nl/uk/th)
                              oraz końcową macierzą pomyłek i wydajnością.
- report_data/              — kompletne dane wejściowe (metrics.jsonl,
                              eval_frozen.json, config.json dla 17 modeli
                              ocenionych 1:1 na data/eval_v3 + extra_stats.json
                              + eval_showcase.png).

Jak uruchomić:
1. Rozpakuj archiwum do dowolnego folderu.
2. Wymagane pakiety Python (standardowy stack data science):
   pip install jupyter numpy pandas matplotlib pillow
3. Otwórz notebook:
   jupyter lab sprawozdanie_v1_v12.ipynb
   i wybierz Kernel -> Restart & Run All (wykonuje się w ~10 sekund, bez GPU).

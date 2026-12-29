# Single-attack reports

After [generating the images](../images/README.md), run the corresponding command from the repository root.

```bash
python scripts/evaluate_single_attacks.py
python scripts/evaluate_single_attacks.py --watermark gs
```

Find each method under `evaluation/reports/single/`. Open `decode_summary.csv` in `decode/` or `decode_after_correction/` for per-attack BitAcc and TPR.

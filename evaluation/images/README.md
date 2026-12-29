# Evaluation images

Run either command from the repository root to generate the corresponding dataset.

```bash
python scripts/generate_t2smark.py
python scripts/generate_gs.py
```

Generation writes original watermarked images and payloads under `gs/` and `t2smark/`. Single-attack evaluation writes intermediate images under `single/`.

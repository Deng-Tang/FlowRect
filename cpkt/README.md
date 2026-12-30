# FlowRect checkpoints

Each epoch updates `latest.pt` and saves an independent checkpoint in `epochs/`, from `epoch_001.pt` to `epoch_040.pt` by default. Use a separate `--save_dir` for a new run to avoid replacing checkpoints with the same epoch number. Logs and previews are stored in `log/` and `vis/`.

Each preview labels five rows from top to bottom: Original, Anchored, Normalized Residual, Attacked, and Rectified.

To evaluate a trained model, place its checkpoint at `cpkt/latest.pt` or pass `--checkpoint PATH`.
These local files are ignored by Git.

Resume training from the repository root.

```bash
python scripts/train_flowrect.py --amp --resume cpkt/latest.pt
```

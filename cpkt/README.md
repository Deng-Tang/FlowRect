# FlowRect checkpoints

Training writes `latest.pt` here after each epoch, alongside `log/` and `vis/`.
To evaluate a trained model, place its checkpoint at `cpkt/latest.pt` or pass `--checkpoint PATH`.
These local files are ignored by Git.

Resume training from the repository root.

```bash
python scripts/train_flowrect.py --amp --resume cpkt/latest.pt
```

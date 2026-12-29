# Training data

Download the [COCO 2017 training images](https://cocodataset.org/#download) and extract train2017.zip here under coco/.
The expected layout is `data/coco/train2017/000000000009.jpg`. No annotations are required.
Use `--coco_dir` to reuse an existing image directory.

Run from the repository root to train with the default directory.

```bash
python scripts/train_flowrect.py --amp
```

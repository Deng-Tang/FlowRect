# FlowRect

Official implementation of **FlowRect: Dense Flow Rectification for Geometrically Robust Inversion-Based Generative Image Watermarking**.

## Directory layout

Run all commands from the repository root. Default paths are relative to this directory.

| Directory | Contents |
| --- | --- |
| [scripts/](scripts/) | Train FlowRect, generate images and run evaluations |
| [flowrect/](flowrect/) | FlowRect models, training and evaluation logic |
| [watermarks/](watermarks/) | T2SMark and Gaussian Shading for SD 2.1 and SD 3.5 |
| [configs/](configs/) | Evaluation prompts and attack settings |
| [data/](data/) | COCO images in `coco/train2017/` |
| [sd_models/](sd_models/) | SD 2.1 in `sd21/` and SD 3.5 Medium in `sd35/` |
| [cpkt/](cpkt/) | FlowRect weights, training logs and previews |
| [evaluation/](evaluation/) | Generated and intermediate images in `images/`, metrics in `reports/` |

## Environment

Training and SD 2.1 evaluation use Python 3.8, PyTorch 2.0.1, torchvision 0.15.2,
CUDA 11.7, diffusers 0.21.4, transformers 4.30.2, and Kornia 0.6.12.

```bash
conda env create -n flowrect -f environment.yml
conda activate flowrect
```

## Data formats

### Training images

Extract the [COCO 2017 training images](https://cocodataset.org/#download) into
[`data/coco/train2017/`](data/README.md). Training saves checkpoints under
[cpkt/](cpkt/README.md).

`--coco_dir` may point to any directory tree containing common image formats.
The loader recursively enumerates and resizes images to 512 by 512.

### Prompt file

Generation accepts JSON Lines with one object per image:

```json
{"sample_id":"00000","sample_index":0,"prompt":"A photograph of a mountain lake.","payload":"0101010101010101010101010101010101010101010101010101010101010101"}
```

`configs/prompts.jsonl` contains the 500 evaluation prompts. They are the first 500 rows after shuffling the training indices of `Gustavosta/Stable-Diffusion-Prompts` (revision `f40484704ca5bdeb389483123ba017897f1bfcdc`) with `random.Random(404).shuffle`.

## Training

Set `--coco_dir` if your training images are outside `./data/coco/train2017`.

```bash
python scripts/train_flowrect.py --amp
```

Adjust `--batch_size` (default: `4`) based on your GPU's computing power.

Training logs appear in the terminal and in `cpkt/log/train.log`. Use `--save_dir` to change the training output directory.

Training runs for 4 base epochs and 36 strong-attack epochs. Each epoch saves a full checkpoint in `cpkt/epochs/` (e.g., `epoch_001.pt`) and updates `cpkt/latest.pt`. To resume an interrupted run, use the following command.

```bash
python scripts/train_flowrect.py --amp --resume cpkt/latest.pt
```

## SD 2.1 model setup

The 500-image SD 2.1 evaluation used [Manojb/stable-diffusion-2-1-base](https://huggingface.co/Manojb/stable-diffusion-2-1-base).

The scripts automatically select `sd_models/sd21/` if it contains `model_index.json`. An explicit `--model` takes precedence.

**Online loading.** The generation and evaluation commands below download the model to `sd_models/sd21/cache/` on first use.

**Offline loading.** To download the model snapshot used in our experiments, run the following command:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Manojb/stable-diffusion-2-1-base",
    revision="0094d483a120f3f33dafbd187ea4aa60d10de75c",
    local_dir="./sd_models/sd21",
    local_dir_use_symlinks=False,
    allow_patterns=[
        "model_index.json", "feature_extractor/*.json", "scheduler/*.json",
        "tokenizer/*", "text_encoder/config.json", "text_encoder/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    ],
)
PY
```

For offline use, copy the snapshot to `sd_models/sd21/` and append `--local_files_only` to each generation and evaluation command.

## Generate and evaluate with FlowRect

Each pair generates 500 watermarked images using `configs/prompts.jsonl` and seed 404, then evaluates FlowRect with `cpkt/latest.pt`. Use `--checkpoint` to select a different checkpoint.

Matching runs reuse cached outputs. If inputs change or the cache cannot be verified, the command stops. Add `--overwrite` to the affected command to rebuild its outputs, or use a separate `--output` directory to keep the previous run. When only the FlowRect checkpoint changes, rerun just the evaluation.

### SD 2.1

**T2SMark + FlowRect**

```bash
python scripts/generate_t2smark.py
python scripts/evaluate_single_attacks.py --methods flowrect
```

**Gaussian Shading + FlowRect**

```bash
python scripts/generate_gs.py
python scripts/evaluate_single_attacks.py --watermark gs --methods flowrect
```

T2SMark uses 40 steps and guidance scale 4.0. Gaussian Shading uses 50 steps and guidance scale 7.5.

### SD 3.5 Medium

Use a separate environment for SD 3.5.

```bash
conda env create -f environment-sd35.yml
conda activate flowrect-sd35
```

Obtain access to [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and sign in with `hf auth login`, or place the Diffusers snapshot in [sd_models/sd35/](sd_models/sd35/README.md) with `model_index.json` at its root. Online loading caches the model in `sd_models/sd35/cache/`. For offline use, append `--local_files_only` to both commands.

**T2SMark + FlowRect**

```bash
python scripts/generate_t2smark.py --sd sd35
python scripts/evaluate_single_attacks.py --sd sd35 --methods flowrect
```

**Gaussian Shading + FlowRect**

```bash
python scripts/generate_gs.py --sd sd35
python scripts/evaluate_single_attacks.py --sd sd35 --watermark gs --methods flowrect
```

Both methods use 40 generation steps, guidance scale 4.0 and 40 inversion steps with an empty prompt.

### Evaluation outputs

Each model and watermark pair uses the same folder name across images and reports.

| Model | T2SMark | Gaussian Shading |
| --- | --- | --- |
| SD 2.1 | `SD21_t2smark/` | `SD21_gs/` |
| SD 3.5 Medium | `SD35_t2smark/` | `SD35_gs/` |

- `evaluation/images/original_images/` contains the original watermarked images and payloads before anchor injection.
- `evaluation/images/attacked_and_corrected_images/` contains `anchored/`, `attacks/` and `corrected_attacks/` for each pair. Only the nine geometric attacks have rectified images in `corrected_attacks/`.
- `evaluation/reports/` contains metrics for each pair. For example, open `evaluation/reports/SD35_gs/decode_after_correction/decode_summary.csv` for per-attack BitAcc and TPR, or `decode_results.csv` in the same folder for per-image scores. Anchor PSNR and SSIM are recorded in `anchor_quality.csv` and `anchor_quality_summary.json` in the pair's report folder.

Evaluation covers Identity and the 15 attacks in [evaluation_attacks.yaml](configs/evaluation_attacks.yaml).

## License

FlowRect is licensed under the [Apache License 2.0](LICENSE).

## Third-party notices

The T2SMark implementation is adapted from the [original T2SMark repository](https://github.com/0xD009/T2SMark) and is distributed under the [Apache License 2.0](LICENSE).

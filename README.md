# FlowRect

Official implementation of **FlowRect: Dense Flow Rectification for Geometrically Robust Inversion-Based Generative Image Watermarking**.

This repository provides two-stage FlowRect training and fixed-strength single-attack evaluation of T2SMark and Gaussian Shading (GS) with and without FlowRect on SD 2.1.

## Directory layout

| Directory | Contents |
| --- | --- |
| [scripts/](scripts/) | Train FlowRect, generate images and run evaluations |
| [flowrect/](flowrect/) | FlowRect models, training and evaluation logic |
| [watermarks/](watermarks/) | T2SMark, Gaussian Shading and shared SD 2.1 utilities |
| [configs/](configs/) | Evaluation prompts and attack settings |
| [data/](data/) | COCO images in `coco/train2017/` |
| [models/](models/) | SD 2.1 in `sd21/` and SD 3.5 storage in `sd35/` |
| [cpkt/](cpkt/) | FlowRect weights, training logs and previews |
| [evaluation/](evaluation/) | Generated and intermediate images in `images/`, metrics in `reports/` |

## Environment

The experiments were run with Python 3.8, PyTorch 2.0.1, torchvision 0.15.2,
CUDA 11.7, diffusers 0.21.4, transformers 4.30.2, and Kornia 0.6.12.

```bash
conda env create -n flowrect -f environment.yml
conda activate flowrect
```

## Data formats

### Training images

Extract the [COCO 2017 training images](https://cocodataset.org/#download) into
[`data/coco/train2017/`](data/README.md). Training saves checkpoints under
[cpkt/](cpkt/README.md). Evaluation also accepts the previous
`./runs/flowrect/latest.pt` location if `./cpkt/latest.pt` is absent.

`--coco_dir` may point to any directory tree containing common image formats.
The loader recursively enumerates and resizes images to 512 by 512.

### Prompt file

Generation accepts JSON Lines with one object per image:

```json
{"sample_id":"00000","sample_index":0,"prompt":"A photograph of a mountain lake.","payload":"0101010101010101010101010101010101010101010101010101010101010101"}
```

`sample_id`, `sample_index`, and the 64-bit `payload` are optional. When no
payload is supplied, a deterministic 64-bit payload is generated from
`seed + sample_index`.

`configs/prompts.jsonl` contains the 500 evaluation prompts. They are the first 500 rows after shuffling the training indices of `Gustavosta/Stable-Diffusion-Prompts` (revision `f40484704ca5bdeb389483123ba017897f1bfcdc`) with `random.Random(404).shuffle`. See `configs/prompts.example.jsonl` for more examples.

## Training

Run these commands from the repository root. Set `--coco_dir` if your training images are outside `./data/coco/train2017`.

```bash
python scripts/train_flowrect.py --amp
```

Training logs appear in the terminal and in `cpkt/log/train.log`. Use `--save_dir` to change the training output directory.

Training runs for 4 base epochs and 36 strong-attack epochs. Each epoch updates `cpkt/latest.pt`. To resume an interrupted run, use the following command.

```bash
python scripts/train_flowrect.py --amp --resume cpkt/latest.pt
```

## SD 2.1 model setup

The 500-image SD 2.1 evaluation used [Manojb/stable-diffusion-2-1-base](https://huggingface.co/Manojb/stable-diffusion-2-1-base).

The scripts automatically select `models/sd21/` if it contains `model_index.json`. An explicit `--model` takes precedence. SD 3.5 generation and evaluation are not included.

**Online loading.** The generation and evaluation commands below download and cache the model on first use.

**Offline loading.** To prepare the snapshot used on the evaluation server, run this once on a machine with internet access and the environment above activated:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Manojb/stable-diffusion-2-1-base",
    revision="0094d483a120f3f33dafbd187ea4aa60d10de75c",
    local_dir="./models/sd21",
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

For offline use, copy the snapshot to `models/sd21/` and append `--local_files_only` to each generation and evaluation command.

## Generate and evaluate

Run either pair of commands from the repository root on a CUDA machine.
Both methods use the 500 prompts in `configs/prompts.jsonl` and seed 404.

Each evaluation command runs two experiments by default (`--methods direct,flowrect`)
for the selected watermarking method (T2SMark by default, or Gaussian Shading with `--watermark gs`).

- **Base method (`direct`)**. The evaluator attacks the original watermarked images and sends them directly to the selected method’s extractor. It skips both anchor injection and geometric rectification.
- **Base method with FlowRect (`flowrect`)**. The evaluator loads `cpkt/latest.pt`, injects anchors before applying attacks, and rectifies geometrically distorted images before extraction.

### T2SMark

```bash
python scripts/generate_t2smark.py
python scripts/evaluate_single_attacks.py
```

Generation uses `configs/prompts.jsonl` and saves to `./evaluation/images/t2smark` by default.

```text
evaluation/images/t2smark/
├── generation_manifest.json
├── payloads.jsonl
└── watermarked/
```

### Gaussian Shading

```bash
python scripts/generate_gs.py
python scripts/evaluate_single_attacks.py --watermark gs
```

GS uses the adaptive 64-bit layout with 4 x 4 cells, 50 generation and
inversion steps, and generation guidance 7.5. It stores images and keys in
`evaluation/images/gs/`. The decoder votes within each cell and then across 16 tiles.
Detection uses a binomial threshold (51 matching bits at the default target FPR).
Results go to `evaluation/reports/single/GS/` and `evaluation/reports/single/GS_plus_FlowRect/`.
Use the pinned environment for reproducibility. Initial noise may vary across
PyTorch versions and CPU platforms.

### Evaluate only the base method

After generating the corresponding dataset, run one of the commands below
to evaluate T2SMark or Gaussian Shading alone under the same attacks.
These commands still require SD 2.1 and the generated images and payloads,
but you can skip FlowRect training and omit the FlowRect checkpoint.

```bash
# T2SMark only
python scripts/evaluate_single_attacks.py --methods direct

# Gaussian Shading only
python scripts/evaluate_single_attacks.py --watermark gs --methods direct
```

### Single-attack reports

Evaluation writes reports to `evaluation/reports/single/`. Use `--dataset` or `--checkpoint` to override the inputs.

Intermediate images go to `evaluation/images/single/`. With an explicit `--output`, images and reports share that directory unless you set `--image_output` separately.

Open `decode_summary.csv` in `decode/` for the base method or `decode_after_correction/` for FlowRect.

Each method reports per-image scores in `decode_results.csv` and per-attack bit accuracy and TPR in `decode_summary.csv` and `decode_summary.json`. FlowRect also reports PSNR and SSIM in `anchor_quality.csv` and `anchor_quality_summary.json`.

Evaluation includes Identity and the 15 attacks in [evaluation_attacks.yaml](configs/evaluation_attacks.yaml).
FlowRect corrects the nine geometric attacks.

## License

FlowRect is licensed under Apache 2.0. See [LICENSE](LICENSE). External dependencies, models, and datasets retain their upstream terms.

## Third-party notices

<details>
<summary>Third-party notices and T2SMark license</summary>

`watermarks/t2smark.py` contains an adapted, device-parameterized
implementation of the released T2SMark keyed latent code and inversion
procedure. The released implementation is provided under the Apache License,
Version 2.0. The full license text is included below.

Stable Diffusion, Diffusers, PyTorch, torchvision, Kornia, SciPy,
scikit-image, NumPy, Pillow, Transformers, and the other packages listed in
the environment file remain subject to their respective upstream licenses.

### T2SMark license

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work.

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including the
      original version of the Work and any modifications or additions to
      that Work or Derivative Works thereof, that is intentionally submitted
      to Licensor for inclusion in the Work by the copyright owner or by an
      individual or Legal Entity authorized to submit on behalf of the
      copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control
      systems, and issue tracking systems that are managed by, or on behalf
      of, the Licensor for the purpose of discussing and improving the Work,
      but excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work or
      a Contribution incorporated within the Work constitutes direct or
      contributory patent infringement, then any patent licenses granted
      to You under this License for that Work shall terminate as of the
      date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or Derivative
          Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work, excluding
          those notices that do not pertain to any part of the Derivative
          Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one of
          the following places: within a NOTICE text file distributed as
          part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and do not
          modify the License. You may add Your own attribution notices
          within Derivative Works that You distribute, alongside or as an
          addendum to the NOTICE text from the Work, provided that such
          additional attribution notices cannot be construed as modifying
          the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions for
      use, reproduction, or distribution of Your modifications, or for any
      such Derivative Works as a whole, provided Your use, reproduction,
      and distribution of the Work otherwise complies with the conditions
      stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or agreed
      to in writing, Licensor provides the Work (and each Contributor
      provides its Contributions) on an "AS IS" BASIS, WITHOUT WARRANTIES
      OR CONDITIONS OF ANY KIND, either express or implied, including,
      without limitation, any warranties or conditions of TITLE,
      NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR
      PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this
      License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all other
      commercial damages or losses), even if such Contributor has been
      advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer, and
      charge a fee for, acceptance of support, warranty, indemnity, or
      other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Do not include
      the brackets.) The text should be enclosed in the appropriate
      comment syntax for the file format.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>

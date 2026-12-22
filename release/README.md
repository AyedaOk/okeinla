# Use Okeinla 1.2

Run `sha256sum -c SHA256SUMS` inside the model snapshot. Below, `SNAP` is its absolute path. For Python tools, run `uv sync --group export` from the source root (Python 3.13+) and activate `.venv`.

**Inference.** Pass a black-level corrected, white-level normalized float32 RGGB tile `[1,4,512,512]` without white balance. The opset-20 ONNX returns `[1,3,1024,1024]` linear camera RGB. Use mirror-cropped edge padding. Match each tile's output gain to the input mosaic before blending or color conversion; the gain can be negative, so keep signed float values until after gain recovery. See the snapshot's `onnx/model.json`.

For linear input, demosaic and convert to linear Rec.2020 without white balance or exposure boost. `model_linear.onnx` takes and returns float32 `[1,3,512,512]`. Match the output mean to the input mean per tile with signed gain before clipping. See the [linear training recipe](linear/README.md).

**Packaging.** Ship the published `darktable/okeinla.dtmodel`, or rebuild it from the benchmarked ONNX (from the source root):

```sh
python release/package.py "$SNAP/onnx/model_bayer.onnx" okeinla.dtmodel \
  --linear "$SNAP/onnx/model_linear.onnx"
sha256sum okeinla.dtmodel  # compare dtmodel_sha256 in release.json
```

To export from PyTorch for development, run the command below from `src/rawnind`. The exporter checks ONNX Runtime against PyTorch. A fresh export can differ in bytes; use the published ONNX for release packages.

```sh
python tools/export_darktable_model.py --model-dir ../../release \
  --checkpoint "$SNAP/pytorch/iter_100000.pt" --version 1.1 \
  --id rawdenoise-okeinla --name Okeinla --output-dir ../../tmp/dev-export
```

## Fine-tuning

This section describes the Bayer model carried forward from 1.1.

Start with both `pytorch/iter_2940000.pt` and `.pt.opt` from [1.0](https://huggingface.co/AyedaOk/okeinla/tree/7d4480d305ac9a425832afb9c110ee0b1af0200a). Place them at the first config's `load_path` and beside it, respectively. The historical 2,940,000 label corresponds to Adam step 11,425. The fine-tune counts completed optimizer updates, including short data-loader passes.

| Config in `release/configs/` | Fine-tune updates | Adam step at end |
|---|---:|---:|
| `m8_no_vgg_20k.yaml` | 0 → 20,000 | 31,425 |
| `m8_no_vgg_100k.yaml` | 20,000 → 35,000 | 46,425 |
| `m8_no_vgg_100k_resume35k.yaml` | 35,000 → 100,000 | 111,425 |

All stages kept Adam's moments (β₁=0.9, β₂=0.999, ε=1e-8). The first reset only the LR to `2e-6`; the resumes kept it. No warmup or LR reduction occurred. The loss combines shadow-weighted L1 (0.16) and MS-SSIM loss (0.84) after gamma conversion, with no VGG network or ImageNet weights for this stage. See `src/common/libs/pt_losses.py` for the implementation.

**Data.** Supply [RawNIND](https://doi.org/10.14428/DVN/DEQCIM) Bayer scenes under `datasets/RawNIND/src/Bayer` and the Okeinla scenes under `../dataset/okeinla-dataset` (paths relative to the source root). Preserve each scene's `gt/` directory. In a fresh workspace, run from `src/rawnind`:

```sh
export OPENCV_IO_ENABLE_OPENEXR=1
mkdir -p ../../tmp
python tools/rebuild_okeinla_crops.py
python tools/prepare_pilot_alignments.py
```

The rebuild used 2,163 RawNIND and 1,129 Okeinla RAWs, packed Bayer crops up to 1024, OpenCV edge-aware demosaicing for RGB targets and 256-pixel training crops. The alignment tool pairs each usable reference with shots in its scene, computes gain and loss masks, and records crop coordinates in full-resolution RGB pixels. RawNIND yielded 4,803 eligible pairs of 4,830; Okeinla yielded 3,950 of 3,950 (alignment loss ≤0.035, mask mean ≥0.8).

The three configs use the same scene reserves. [verified_split.json](verified_split.json) records 240 training scenes, 31 validation and 31 test. The runtime loaders contained 6,853 / 857 / 1,043 pairs respectively. The noisy-pair dataset supplies all four batch items, with four crops per item; the listed extra-clean descriptors are unused.

Run in fresh model output directories. The original middle run targeted 100k but resumed from its 35k milestone. The override below stops at that boundary without editing the published config:

```sh
python finetune.py --config ../../release/configs/m8_no_vgg_20k.yaml
python finetune.py --config ../../release/configs/m8_no_vgg_100k.yaml --tot_steps 35000
python finetune.py --config ../../release/configs/m8_no_vgg_100k_resume35k.yaml
```

The model snapshot includes the final optimizer, but not the intermediate milestones, exact local RAW inventory, generated crops, masks or descriptors. Rebuild those inputs or supply the prepared trees; descriptor paths and hashes depend on the local layout. Seed 2026 with `deterministic: false` does not guarantee bitwise retraining.

## Evaluation

On 133 paired Sony A7C II images in `darktable-ai-direct-rgb-v1`, the published ONNX scored **47.603752 dB PSNR, 0.996956 MS-SSIM, 0.541995 HFEN and 1.142500 mean ΔE00**. This full-image comparison uses native RGB predictions, not the historical darktable DNG pipeline or the training test reserve. [Benchmark protocol](../benchmark/benchmark.md); [dataset revision and scorer hashes](../release.json). Training-set independence has not been established.

Separately, at update 100,000 the trainer recorded validation MSE `3.0001912673397997e-05`, MS-SSIM **loss** `0.0037239295459822984` and no-VGG loss `0.0074712249689362995`. The [MOF self-assessment](../docs/okeinla-1.0-29m.yml) covers **1.0 only**.

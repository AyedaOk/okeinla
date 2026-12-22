# Okeinla 1.2 linear RGB

M9 trained NAFNet32 from scratch at `3e-4` with the RawForge detail loss and validation-driven LR reductions. `m9_initial.yaml` records the settings and stops at the selected original checkpoint label, `1124802`. The historical run crossed that label after several resumes. `m9_no_vgg.yaml` keeps its Adam state, resets LR to `2e-6` and runs 100,000 more updates with shadow-weighted L1 (0.16) and MS-SSIM loss (0.84). Both stages draw four images and four 256×256 crops per image, use two microbatches of eight, and sample X-Trans with 25% probability.

## Data and training

Use the RawNIND Bayer and X-Trans RAWs plus the Okeinla Bayer RAWs. Rebuild Bayer crops and alignment descriptors as described in the [Bayer recipe](../README.md). For X-Trans, put the RAFs and their `gt/` folders in `datasets/RawNIND/src/X-Trans`. From `src/rawnind`, run:

```sh
export OPENCV_IO_ENABLE_OPENEXR=1
python tools/prepare_m9_xtrans.py
python tools/pair_m9_xtrans.py
```

The X-Trans tools require darktable-cli and use Markesteijn 3-pass without white balance. They write a pairing descriptor under `datasets/RawNIND_XTrans_m9/`. Combine the two Bayer descriptors and the X-Trans descriptor into `datasets/m9_linear/pairs.yaml`, a single YAML list. Keep Bayer rows with crops, alignment loss ≤0.035 and mask mean ≥0.8. Keep scene IDs as recorded in `split.json` and retain the validation and test reserves from the configs. The original run used 5,776 training, 1,387 validation and 1,556 test pairs. The snapshot does not include the frozen local descriptor, generated crops or the historical `1124802` warm start. [Input contract](input-contract.json).

```sh
python train_denoiser_prgb2prgb.py --config ../../release/linear/m9_initial.yaml --device 0
# Place the resulting weights and matching .pt.opt at load_path in m9_no_vgg.yaml.
python train_denoiser_prgb2prgb.py --config ../../release/linear/m9_no_vgg.yaml --device 0
```

Export the published weights from `src/rawnind`, where `SNAP` is the absolute snapshot path:

```sh
python tools/export_darktable_model.py --model-dir "$SNAP/training/linear" \
  --checkpoint "$SNAP/pytorch/iter_1224802.pt" --version 1.2 \
  --id rawdenoise-okeinla --name Okeinla --output-dir ../../tmp/linear-export
```

## Evaluation

On 133 paired RAWs, checkpoint `1224802` scored 47.438230 dB PSNR, 0.996860 MS-SSIM, 0.551375 HFEN and 1.281747 mean ΔE00. The benchmark used shared source/reference alignment and exposure with M9's own tiled RGB inference. Across four selected background crops, the mean 8 px diagonal and 16 px grid amplitudes fell from 0.595% and 0.532% to 0.080% and 0.080%. The 92k checkpoint had the highest PSNR; the release uses 100k for its lower measured pattern amplitudes. This benchmark does not establish training-set independence.

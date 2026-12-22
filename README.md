# Okeinla 1.2

Okeinla is a RAW denoiser built on [RawNIND](https://github.com/trougnouf/rawnind_jddc) and NAFNet. The darktable package contains two models: one that denoises and demosaics Bayer RAWs in one pass, and one that denoises linear Rec.2020 RGB after demosaicing, including X-Trans images.

- [Download the darktable package, ONNX models, PyTorch weights and optimizer states](https://huggingface.co/AyedaOk/okeinla)
- [Inference, export and training](release/README.md) · [Artifact checksums](release.json) · [Okeinla dataset](https://huggingface.co/datasets/AyedaOk/okeinla-dataset)

## Version history

- **1.2:** Keeps the 1.1 Bayer model and adds the linear Rec.2020 RGB denoiser.
- **[1.1](https://huggingface.co/AyedaOk/okeinla/tree/v1.1):** Fine-tunes the original Bayer model for 100,000 Adam updates without VGG perceptual loss.
- **[1.0](https://huggingface.co/AyedaOk/okeinla/tree/v1.0):** Original Bayer denoising and demosaicing model.

## Setup

Use Python 3.13 or newer and [uv](https://docs.astral.sh/uv/):

```sh
uv sync
cd src/rawnind
export OPENCV_IO_ENABLE_OPENEXR=1
```

Run training and tools from `src/rawnind`.

## Credits

- **RawNIND:** Benoit Brummer and Christophe De Vleeschouwer,
  *Learning Joint Denoising, Demosaicing, and Compression from the Raw Natural
  Image Noise Dataset* (2025), [paper](https://arxiv.org/abs/2501.08924).
- **RawForge / Restorer:** Okeinla uses a loss recipe derived from its
  [training code](https://github.com/rymuelle/Restorer).
- **NAFNet:** Liangyu Chen, Xiaojie Chu, Xiangyu Zhang, and Jian Sun,
  *Simple Baselines for Image Restoration* (ECCV 2022),
  [code](https://github.com/megvii-research/NAFNet).

## License

Code and model weights: GPLv3. Okeinla and RawNIND datasets: CC BY-SA 4.0.
See [LICENSE](LICENSE) and the [NAFNet MIT notice](licenses/NAFNet-MIT.txt).

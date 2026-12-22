"""Pack the published Okeinla ONNX and darktable config into a .dtmodel."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--linear", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    release = json.loads((here.parent / "release.json").read_text())
    models = []
    for name, path, digest in (
        ("model_bayer.onnx", args.onnx, release["onnx_sha256"]),
        ("model_linear.onnx", args.linear, release["linear"]["onnx_sha256"]),
    ):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            parser.error(f"{path} does not match the {name} hash in release.json")
        models.append((name, data))
    sources = (
        ("config.json", here / "darktable-config.json"),
        ("LICENSE", here.parent / "LICENSE"),
        ("NAFNet-MIT.txt", here.parent / "licenses/NAFNet-MIT.txt"),
    )
    entries = [(name, path.read_bytes()) for name, path in sources]
    with ZipFile(args.output, "x") as archive:
        for name, data in [*entries, *models]:
            archive.writestr(ZipInfo("rawdenoise-okeinla/" + name), data,
                             compress_type=ZIP_DEFLATED, compresslevel=6)

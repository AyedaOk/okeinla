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
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    release = json.loads((here.parent / "release.json").read_text())
    model = args.onnx.read_bytes()
    if hashlib.sha256(model).hexdigest() != release["onnx_sha256"]:
        parser.error("expected the published 1.1 model_bayer.onnx (see release.json)")
    config = (here / "darktable-config.json").read_bytes()
    with ZipFile(args.output, "x") as archive:
        for name, data in (("config.json", config), ("model_bayer.onnx", model)):
            archive.writestr(ZipInfo("rawdenoise-okeinla/" + name), data,
                             compress_type=ZIP_DEFLATED, compresslevel=6)

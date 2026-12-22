import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import OpenImageIO as oiio
import rawpy


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'datasets/RawNIND/src/X-Trans'
DEST = ROOT / 'datasets/RawNIND_XTrans_m9'
TEMPLATE = Path(__file__).resolve().parents[1] / 'config/dt4_xtrans_to_linrec2020.xmp'
XYZ_TO_REC2020 = np.array([[1.71666343, -0.35567332, -0.25336809],
                         [-0.66667384, 1.61645574, 0.0157683],
                         [0.01764248, -0.04277698, 0.94224328]], dtype=np.float32)


def native_xmp(path):
    for prefix, uri in [('x', 'adobe:ns:meta/'), ('rdf', 'http://www.w3.org/1999/02/22-rdf-syntax-ns#'),
                        ('darktable', 'http://darktable.sf.net/')]:
        ET.register_namespace(prefix, uri)
    tree = ET.parse(TEMPLATE)
    ns = '{http://darktable.sf.net/}'
    rdf = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
    seq = tree.find('.//' + ns + 'history/' + rdf + 'Seq')
    for item in list(seq):
        op = item.get(ns + 'operation')
        if op == 'rawprepare':
            seq.remove(item)
        elif op in ('temperature', 'colorin', 'colorout'):
            item.set(ns + 'enabled', '0')
    for i, item in enumerate(seq):
        item.set(ns + 'num', str(i))
    tree.find('.//' + rdf + 'Description').set(ns + 'history_end', str(len(seq)))
    tree.write(path, encoding='utf-8', xml_declaration=True)


def read_image(path):
    image = oiio.ImageInput.open(str(path))
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    try:
        spec = image.spec()
        pixels = image.read_image(format=oiio.FLOAT)
        if pixels is None or spec.nchannels != 3 or not np.isfinite(pixels).all():
            raise ValueError(f'Invalid RGB image {path}')
        return pixels
    finally:
        image.close()


def convert(source, work):
    relative = source.relative_to(SOURCE)
    output = DEST / 'proc/lin_rec2020' / relative.with_suffix('.exr')
    record_path = DEST / 'metadata' / relative.with_suffix('.json')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record['sha256'] != digest or not output.is_file():
            raise ValueError(f'Changed/incomplete conversion {source}')
        return record
    if output.exists():
        raise FileExistsError(output)
    with rawpy.imread(str(source)) as raw:
        if raw.raw_pattern is None or raw.raw_pattern.shape != (6, 6):
            raise ValueError(f'Not an X-Trans capture: {source}')
        matrix = np.asarray(raw.rgb_xyz_matrix[:3], dtype=np.float32)
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-8:
            raise ValueError(f'Invalid camera matrix: {source}')
        metadata = {'black': raw.black_level_per_channel, 'white': raw.white_level,
                    'rgb_xyz_matrix': matrix.tolist()}
    with tempfile.TemporaryDirectory(dir=work) as directory:
        temporary = Path(directory)
        shutil.copy2(source, temporary / 'input.raf')
        native_xmp(temporary / 'native.xmp')
        command = ['darktable-cli', str(temporary / 'input.raf'), str(temporary / 'native.xmp'),
                   str(temporary / 'discard.exr'), '--apply-custom-presets', 'false', '--core',
                   '--disable-opencl', '--threads', '1', '--configdir', str(temporary / 'config'),
                   '--cachedir', str(temporary / 'cache'), '--library', ':memory:',
                   '--dump-pipe', 'demosaic', '--dumpdir', str(temporary),
                   '--conf', 'write_sidecar_files=never', '--conf', 'plugins/imageio/format/exr/bpp=32']
        result = subprocess.run(command, capture_output=True, text=True, timeout=180,
                                env={**os.environ, 'LC_ALL': 'C', 'OMP_NUM_THREADS': '1'})
        log = DEST / 'logs' / relative.with_suffix('.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(result.stdout + result.stderr)
        result.check_returncode()
        dumps = list((temporary / 'export').glob('*demosaic_cpu_out_C.pfm'))
        if len(dumps) != 1:
            raise ValueError(f'Expected one full demosaic buffer, got {dumps}')
        camera = read_image(dumps[0])
        rgb = camera @ (XYZ_TO_REC2020 @ np.linalg.inv(matrix)).T
        if not np.isfinite(rgb).all():
            raise ValueError(f'Nonfinite conversion {source}')
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = oiio.ImageOutput.create(str(output))
        spec = oiio.ImageSpec(rgb.shape[1], rgb.shape[0], 3, oiio.FLOAT)
        spec.attribute('oiio:ColorSpace', 'lin_rec2020')
        if not writer.open(str(output), spec):
            raise ValueError(writer.geterror())
        try:
            if not writer.write_image(rgb):
                raise ValueError(writer.geterror())
        finally:
            writer.close()
        record = {'source': str(source), 'sha256': digest, 'output': str(output),
                  'scene': relative.parts[0], 'is_gt': 'gt' in relative.parts,
                  'shape': list(rgb.shape), 'metadata': metadata, 'command': command,
                  'demosaic': 'darktable 5.0.1, Markesteijn 3-pass (method 1026), color smoothing off',
                  'wb': 'none', 'normalization': 'darktable per-image rawprepare defaults',
                  'matrix': 'LibRaw rgb_xyz_matrix inverse then XYZ D65 to Rec.2020',
                  'highlights': 'disabled', 'dtype': 'float32', 'clipping_after_matrix': False}
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=2) + '\n')
        return record


def main():
    oiio.attribute('threads', 1)
    DEST.mkdir(parents=True, exist_ok=True)
    work = DEST / 'work'
    work.mkdir(exist_ok=True)
    sources = sorted(p for p in SOURCE.rglob('*') if p.suffix.lower() == '.raf' and p.is_file())
    if not sources:
        raise ValueError('No X-Trans sources')
    records, failures = [], []
    for index, source in enumerate(sources):
        try:
            records.append(convert(source, work))
        except Exception as error:
            failures.append({'source': str(source), 'error': repr(error)})
        print(f'{index + 1}/{len(sources)} converted={len(records)} failed={len(failures)}', flush=True)
    report = {'source_count': len(sources), 'converted': records, 'failures': failures,
              'status': 'converted_not_split_or_training_ready'}
    (DEST / 'conversion_inventory.json').write_text(json.dumps(report, indent=2) + '\n')
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()

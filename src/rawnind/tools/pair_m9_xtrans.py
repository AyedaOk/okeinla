import collections
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import OpenImageIO as oiio
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rawnind.libs import rawproc
from prepare_m9_xtrans import DEST, SOURCE, read_image, XYZ_TO_REC2020


def match(anchor, target):
    if anchor.shape != target.shape or min(anchor.shape[:2]) < 1024:
        raise ValueError('Mismatched or too-small capture dimensions')
    h, w = anchor.shape[:2]
    y, x = (h - 1024) // 2, (w - 1024) // 2
    a = np.moveaxis(anchor[y:y+1024, x:x+1024], -1, 0)
    b = np.moveaxis(target[y:y+1024, x:x+1024], -1, 0)
    shift, loss = rawproc.find_best_alignment(a, b, return_loss_too=True)
    return shift, loss


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    oiio.attribute('threads', 1)
    inventory = json.loads((DEST / 'conversion_inventory.json').read_text())
    scenes = collections.defaultdict(list)
    for record in inventory['converted']:
        scenes[record['scene']].append(record)
    manifest = DEST / 'pairs.yaml'
    if manifest.exists():
        raise FileExistsError(manifest)
    rows, exclusions = [], []
    for scene, records in sorted(scenes.items()):
        references = [r for r in records if r['is_gt']]
        for noisy in (r for r in records if not r['is_gt']):
            identity = hashlib.sha256(noisy['source'].encode()).hexdigest()[:20]
            directory = DEST / 'pairs' / scene / identity
            cached = directory / 'row.json'
            if cached.exists():
                rows.append(json.loads(cached.read_text()))
                continue
            try:
                target = read_image(noisy['output'])
                candidates = []
                for reference in references:
                    try:
                        shift, loss = match(read_image(reference['output']), target)
                        candidates.append((loss, reference['source'], reference, shift))
                    except (ValueError, AssertionError) as error:
                        exclusions.append({'noisy': noisy['source'], 'reference': reference['source'],
                                           'reason': repr(error), 'scope': 'candidate'})
                if not candidates:
                    raise ValueError('No compatible reference')
                _, _, reference, shift = min(candidates, key=lambda item: (item[0], item[1]))
                anchor = read_image(reference['output'])
                a, b = rawproc.shift_images(np.moveaxis(anchor, -1, 0), np.moveaxis(target, -1, 0), shift)
                if b.mean() <= 1e-8 or a.mean() <= 1e-8:
                    raise ValueError('Nonpositive exposure mean')
                gain = float(a.mean() / b.mean())
                loss = float(np.abs(a - b * gain).mean())
                mask = rawproc.make_loss_mask(a, b)
                camera = (np.asarray(reference['metadata']['rgb_xyz_matrix']) @ np.linalg.inv(XYZ_TO_REC2020)) @ a.reshape(3, -1)
                mask *= (camera.max(axis=0).reshape(mask.shape) < .99)
                if loss > .035 or float(mask.mean()) < .8:
                    raise ValueError(f'Pair quality rejected: loss={loss}, mask={mask.mean()}')
                directory.mkdir(parents=True, exist_ok=True)
                mask_path = directory / 'mask.npy'
                np.save(mask_path, mask[None].astype(np.float32))
                crops = []
                for y in range(0, a.shape[1] - 1024 + 1, 768):
                    for x in range(0, a.shape[2] - 1024 + 1, 768):
                        region = mask[y:y+1024, x:x+1024]
                        if region.mean() < .8 or region[384:640, 384:640].mean() < .8:
                            continue
                        gt_path = directory / f'gt_{x}_{y}.npy'
                        noisy_path = directory / f'noisy_{x}_{y}.npy'
                        np.save(gt_path, a[:, y:y+1024, x:x+1024].astype(np.float32))
                        np.save(noisy_path, b[:, y:y+1024, x:x+1024].astype(np.float32))
                        crops.append({'coordinates': [x, y], 'gt_linrec2020_fpath': str(gt_path),
                                      'f_linrec2020_fpath': str(noisy_path)})
                if not crops:
                    raise ValueError('No valid 1024-pixel crop')
                row = {'image_set': 'XTrans/' + scene, 'source_scene': scene, 'is_bayer': False,
                       'gt_fpath': reference['source'], 'f_fpath': noisy['source'],
                       'gt_linrec2020_fpath': reference['output'], 'f_linrec2020_fpath': noisy['output'],
                       'best_alignment': [0, 0], 'preapplied_alignment': list(shift),
                       'best_alignment_loss': loss, 'rgb_gain': gain, 'mask_mean': float(mask.mean()),
                       'mask_fpath': str(mask_path), 'crops': crops}
                cached.write_text(json.dumps(row, indent=2) + '\n')
                rows.append(row)
            except Exception as error:
                exclusions.append({'noisy': noisy['source'], 'reason': repr(error), 'scope': 'pair'})
        print(scene, 'pairs', len(rows), 'exclusions', len(exclusions), flush=True)
    other = [str(p) for p in SOURCE.rglob('*') if p.is_file() and p.suffix.lower() != '.raf']
    with manifest.open('x') as file:
        yaml.safe_dump(rows, file, sort_keys=False)
    (DEST / 'pairing_report.json').write_text(json.dumps({'pairs': len(rows),
        'crops': sum(len(r['crops']) for r in rows), 'exclusions': exclusions,
        'non_raw_exclusions': other, 'selection': 'lowest central alignment L1 among same-scene GT captures'}, indent=2))


if __name__ == '__main__':
    main()

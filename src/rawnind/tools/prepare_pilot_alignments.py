import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rawnind.libs import rawproc
from rawnind.tools.prep_image_dataset import fetch_crops_list


RAW_EXTENSIONS = {'.arw', '.crw', '.cr2', '.cr3', '.nef', '.rw2', '.dng', '.orf', '.pef'}
DATASETS = ('RawNIND_rebuild_20261024', 'RawNIND_Okeinla_rebuild_20261024')


def prepare(dataset, root):
    destination = root / 'datasets' / dataset
    lock = (destination / 'prepare.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((destination / 'rebuild.json').read_text())
    if manifest['status'] != 'crop_generation_complete':
        raise ValueError(f'Crop generation incomplete: {destination}')
    records = {}
    for name in ('completed.jsonl', 'supplement-crw.jsonl'):
        path = destination / name
        if path.exists():
            for line in path.read_text().splitlines():
                item = json.loads(line)
                records[item['raw']] = item
    if set(records) != set(manifest['raw_files']):
        raise ValueError('Completion records do not match source manifest')
    source = destination / 'src/Bayer'
    usable = {relative for relative, record in records.items() if not record['exposure_rejected']}
    journal = destination / 'alignment.jsonl'
    rows = []
    if journal.exists():
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
    completed = {(row['gt_fpath'], row['f_fpath']) for row in rows}
    jobs = []
    skipped = []
    for scene in sorted(source.iterdir()):
        if not scene.is_dir() or not (scene / 'gt').is_dir():
            continue
        paths = sorted(p for p in scene.rglob('*') if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS
                       and str(p.relative_to(source)) in usable)
        references = [p for p in paths if p.parent.name == 'gt']
        if not references:
            skipped.append(scene.name)
            continue
        for reference in references:
            for path in paths:
                if (str(reference), str(path)) not in completed:
                    jobs.append((scene.name, reference, path))
    with journal.open('a') as progress:
        for index, (scene, reference, path) in enumerate(jobs):
            pair = hashlib.sha256(f'{reference}\n{path}'.encode()).hexdigest()[:20]
            print(f'{dataset}: alignment {index + 1}/{len(jobs)} {scene} {path.name}', flush=True)
            row = rawproc.get_best_alignment_compute_gain_and_make_loss_mask(dict(
                ds_dpath=str(source), image_set=scene,
                gt_file_endpath=str(reference.relative_to(source / scene)),
                f_endpath=str(path.relative_to(source / scene)),
                masks_dpath=str(destination / 'masks_0.4' / pair),
            ))
            row['crops'] = fetch_crops_list(scene, str(reference), str(path), True, str(destination))
            row['crop_coordinate_space'] = 'full_resolution_rgb'
            if not row['crops']:
                raise ValueError(f'No matching crops for {reference} and {path}')
            for crop in row['crops']:
                for key in ('f_bayer_fpath', 'gt_bayer_fpath', 'gt_linrec2020_fpath', 'f_linrec2020_fpath'):
                    if not Path(crop[key]).is_file():
                        raise FileNotFoundError(crop[key])
            row = json.loads(json.dumps(row, default=lambda value: value.item(), allow_nan=False))
            progress.write(json.dumps(row, allow_nan=False) + '\n')
            progress.flush()
            rows.append(row)
    descriptor = destination / f'{dataset}_masks_and_alignments.yaml'
    temporary = descriptor.with_suffix('.yaml.tmp')
    temporary.write_text(yaml.safe_dump(rows, sort_keys=False))
    temporary.replace(descriptor)
    summary = dict(status='alignment_complete', pairs=len(rows),
                   eligible_pairs=sum(r['best_alignment_loss'] <= .035 and r['mask_mean'] >= .8 for r in rows),
                   exposure_rejected=sum(r['exposure_rejected'] for r in records.values()),
                   scenes_without_usable_reference=skipped,
                   descriptor_sha256=hashlib.sha256(descriptor.read_bytes()).hexdigest())
    (destination / 'preparation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    sample = np.load(rows[0]['crops'][0]['f_bayer_fpath'], mmap_mode='r')
    if sample.ndim != 3 or sample.shape[0] != 4 or not np.isfinite(sample).all():
        raise ValueError('Invalid packed Bayer crop')
    lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    for dataset in (args.dataset,) if args.dataset else DATASETS:
        prepare(dataset, root)


if __name__ == '__main__':
    main()

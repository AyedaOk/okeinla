import argparse
import fcntl
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_datasets import create_raw_img_crops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    lock = (root / 'tmp/rebuild_okeinla_crops.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = {
        'RawNIND_rebuild_20261024': root / 'datasets/RawNIND/src/Bayer',
        'RawNIND_Okeinla_rebuild_20261024': root.parent / 'dataset/okeinla-dataset',
    }
    extensions = {'.arw', '.crw', '.cr2', '.cr3', '.nef', '.rw2', '.dng', '.orf', '.pef'}
    jobs = []
    for name, source in sources.items():
        if not source.is_dir():
            raise FileNotFoundError(source)
        destination = root / 'datasets' / name
        if destination.exists() and not args.resume:
            raise FileExistsError(destination)
        paths = sorted(p for p in source.rglob('*') if p.suffix.lower() in extensions and p.is_file())
        if not paths:
            raise ValueError(f'No RAW inputs in {source}')
        jobs.append((source, destination, paths))
    logging.basicConfig(level=logging.INFO)
    for source, destination, paths in jobs:
        (destination / 'src').mkdir(parents=True, exist_ok=True)
        link = destination / 'src/Bayer'
        if link.is_symlink():
            if link.resolve() != source.resolve():
                raise ValueError(f'Unexpected source link: {link}')
        else:
            link.symlink_to(source, target_is_directory=True)
        manifest = {'source': str(source), 'raw_files': [str(p.relative_to(source)) for p in paths],
                    'preprocess_raw_size': 1024, 'train_size': 256,
                    'demosaic': 'OpenCV COLOR_BayerRGGB2RGB_EA', 'status': 'running'}
        manifest_path = destination / 'rebuild.json'
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            for key in ('source', 'preprocess_raw_size', 'train_size', 'demosaic'):
                if previous[key] != manifest[key]:
                    raise ValueError(f'Cannot resume with changed {key}')
        completed = set()
        for name in ('completed.jsonl', 'supplement-crw.jsonl'):
            progress_path = destination / name
            if progress_path.exists():
                for line in progress_path.read_text().splitlines():
                    completed.add(json.loads(line)['raw'])
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        with (destination / 'completed.jsonl').open('a') as progress:
            for index, path in enumerate(paths):
                relative = path.relative_to(source)
                if str(relative) in completed:
                    continue
                print(f'{destination.name} {index + 1}/{len(paths)} {relative}', flush=True)
                result = create_raw_img_crops(
                    str(path), str(destination / 'crops/src/Bayer' / relative.parent),
                    str(destination / 'crops/proc/lin_rec2020' / relative.parent),
                    str(destination / 'metadata' / relative.parent), 1024, 256, True)
                progress.write(json.dumps({'raw': str(relative), 'exposure_rejected': result is False}) + '\n')
                progress.flush()
        manifest['status'] = 'crop_generation_complete'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    lock.close()


if __name__ == '__main__':
    main()

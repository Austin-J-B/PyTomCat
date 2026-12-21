"""Copy a read-only, hash-verified production snapshot for location research.

Uses the configured SSH alias and reads as the service user. It never imports
the application, writes on the server, or copies credentials. Raw snapshots
belong under ignored cache/, not in the research report directory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile


REMOTE = r'''
import datetime, hashlib, io, json, re, subprocess, sys, zipfile
from pathlib import Path
root = Path(REPO)
safe_keys = {'CV_BACKEND', 'CV_GALLERY_PATH', 'CV_ENCODER_WEIGHTS',
             'CV_DETECT_WEIGHTS', 'IDENTIFY_STATION_PRIOR_ENABLED',
             'IDENTIFY_STATION_PRIOR_MAX_DELTA', 'LABELER_RERANK_ANGLES',
             'LABELER_RERANK_ENABLED', 'LABELER_RERANK_TOP_N'}
settings = {}
for line in (root / '.env').read_text().splitlines():
    key, sep, value = line.partition('=')
    if sep and key.strip() in safe_keys:
        settings[key.strip()] = value.strip().strip('"').strip("'")
def gallery_key(path):
    m = re.fullmatch(r'R(\d+(?:\.\d+)*)_cat_DINOv3_gallery\.(npz|pt)', path.name, re.I)
    return (tuple(map(int, m[1].split('.'))), int(m[2].lower() == 'npz')) if m else None
raw = settings.get('CV_GALLERY_PATH', 'auto')
available = [(gallery_key(p), p) for p in (root/'weights').iterdir() if p.is_file() and gallery_key(p)]
gallery = max(available, key=lambda pair: pair[0])[1]
if raw.lower() not in {'', 'auto', 'latest', 'latest_local'}:
    if any(c in raw for c in '*?['):
        available = [(gallery_key(p), p) for p in (root/'weights').glob(Path(raw).name) if gallery_key(p)]
        gallery = max(available, key=lambda pair: pair[0])[1]
    else:
        explicit = Path(raw) if Path(raw).is_absolute() else root/raw
        if explicit.exists(): gallery = explicit
gallery_rel = gallery.relative_to(root).as_posix()
paths = ['TomCatBot Pics.csv', 'cache/catabase/Catabase - CatDatabase.csv',
         'cache/catabase/profiles.json', 'cache/stations.ndjson', gallery_rel,
         'tomcat/stations.py', 'tomcat/vision/vision.py', 'tomcat/config.py',
         'tomcat/services/station_residents.py']
def signature(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ino]
for attempt in range(3):
    before = {rel: signature(root/rel) for rel in paths}
    contents = {rel: (root/rel).read_bytes() for rel in paths}
    after = {rel: signature(root/rel) for rel in paths}
    if before == after: break
else: raise RuntimeError('Production inputs changed during capture; retry later')
photos = [{'name': p.name, 'bytes': p.stat().st_size}
          for p in sorted((root/'cache/PicsOfCats/Pictures').iterdir()) if p.is_file()]
photo_index = json.dumps(photos, ensure_ascii=False).encode()
contents['photo_file_index.json'] = photo_index
feedback = {}
for dirname in ['cache/discord/correct/records', 'cache/discord/incorrect/records']:
    folder = root/dirname
    feedback[dirname] = [json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))] if folder.exists() else []
contents['feedback_records.json'] = json.dumps(feedback, ensure_ascii=False).encode()
manifest = {
    'captured_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'production_revision': subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'], text=True).strip(),
    'production_repository': str(root), 'read_only_capture': True,
    'selected_runtime_settings': settings, 'resolved_gallery': gallery_rel,
    'gallery_resolution': 'Production on-disk files and configured path; no claim about in-memory worker state',
    'stable_stat_check_passed': before == after,
    'photo_files': len(photos),
    'feedback_counts': {k:len(v) for k,v in feedback.items()},
    'files': {rel: {'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest(),
                   'remote_stat':before.get(rel)} for rel,data in contents.items()}
}
contents['snapshot_manifest.json'] = json.dumps(manifest, indent=2).encode()
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_STORED) as archive:
    for rel, data in contents.items(): archive.writestr(rel, data)
sys.stdout.buffer.write(buffer.getvalue())
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssh-host', default='ccc-admin')
    parser.add_argument('--repository', default='/home/tomcat/PyTomCat')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Choose a new output directory to preserve prior snapshots')
    program = 'REPO = ' + repr(args.repository) + '\n' + REMOTE
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', args.ssh_host,
         'sudo', '-n', '-u', 'tomcat', 'python3', '-'],
        input=program.encode(), capture_output=True, timeout=180, check=True,
    )
    with zipfile.ZipFile(io.BytesIO(result.stdout)) as archive:
        manifest = json.loads(archive.read('snapshot_manifest.json'))
        for rel, expected in manifest['files'].items():
            data = archive.read(rel)
            if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
                raise ValueError(f'Transfer hash mismatch: {rel}')
        for info in archive.infolist():
            relative = PurePosixPath(info.filename)
            if relative.is_absolute() or '..' in relative.parts or ':' in info.filename:
                raise ValueError('Unexpected snapshot archive path')
            target = args.output.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
    print(json.dumps({
        'output':str(args.output), 'captured_at_utc':manifest['captured_at_utc'],
        'gallery':manifest['resolved_gallery'], 'files_verified':len(manifest['files']),
        'photo_files':manifest['photo_files'], 'feedback_counts':manifest['feedback_counts'],
    }, indent=2))


if __name__ == '__main__':
    main()

"""Fetch resized, hash-audited research photos without changing production."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile


REMOTE = r'''
import hashlib, io, json, sys, zipfile
from pathlib import Path
from PIL import Image, ImageOps
root=Path('/home/tomcat/PyTomCat/cache/PicsOfCats/Pictures')
buffer=io.BytesIO()
audit={}
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_STORED) as out:
    for item in ITEMS:
        name=item['source_name']
        if Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Invalid source name')
        source=root/name
        before=source.stat()
        data=source.read_bytes()
        after=source.stat()
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise RuntimeError('Photo changed during capture')
        cached=item.get('_cached_audit')
        if cached and hashlib.sha256(data).hexdigest()==cached['original_sha256']:
            audit[str(item['serial'])]=dict(cached,reused_research_copy=True,current_original_verified=True)
            continue
        with Image.open(io.BytesIO(data)) as im:
            original_dimensions=list(im.size)
            orientation=im.getexif().get(274)
            image=ImageOps.exif_transpose(im).convert('RGB')
            oriented_dimensions=list(image.size)
            image.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            encoded=io.BytesIO()
            image.save(encoded,format='JPEG',quality=92)
            encoded=encoded.getvalue()
            research_dimensions=list(image.size)
        sn=item['serial']
        out.writestr(f'sn{sn:05d}.jpg',encoded)
        audit[str(sn)]={'original_sha256':hashlib.sha256(data).hexdigest(),
            'original_bytes':len(data),'original_dimensions':original_dimensions,
            'oriented_dimensions':oriented_dimensions,'exif_orientation':orientation,
            'research_sha256':hashlib.sha256(encoded).hexdigest(),
            'research_dimensions':research_dimensions,'source_name':name}
    out.writestr('audit.json',json.dumps(audit))
sys.stdout.buffer.write(buffer.getvalue())
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('cache/location_context/study_20261116'))
    parser.add_argument('--ssh-host',default='ccc-admin')
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--reuse-work',type=Path,help='Reuse copies only after fresh production-original hash verification')
    args=parser.parse_args()
    plan_bytes=(args.work/'plan.json').read_bytes()
    plan=json.loads(plan_bytes)
    plan_sha=hashlib.sha256(plan_bytes).hexdigest()
    output=args.work/'photos'
    output.mkdir(exist_ok=True)
    manifest_path=output/'photo_manifest.json'
    manifest=json.loads(manifest_path.read_text())if manifest_path.exists()else{
        'plan_sha256':plan_sha,'files':{},'transport':'production original -> EXIF transpose -> maxedge1024 JPEG92 research copy'}
    if manifest['plan_sha256']!=plan_sha:raise ValueError('Existing photos belong to another selection plan')
    todo=[item for item in plan['photos']if str(item['serial'])not in manifest['files']]
    reuse={}
    if args.reuse_work:
        prior_path=args.reuse_work/'photos/photo_manifest.json'
        if prior_path.exists():
            prior=json.loads(prior_path.read_text())
            for item in todo:
                key=str(item['serial']);cached=prior['files'].get(key)
                path=args.reuse_work/'photos'/f"sn{item['serial']:05d}.jpg"
                if cached and cached.get('source_name')==item['source_name'] and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==cached['research_sha256']:
                    item['_cached_audit']=cached
                    reuse[key]=path
    for start in range(0,len(todo),args.batch_size):
        batch=todo[start:start+args.batch_size]
        program='ITEMS='+repr(batch)+'\n'+REMOTE
        result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',args.ssh_host,
             'sudo','-n','-u','tomcat','/home/tomcat/PyTomCat/.venv/bin/python','-'],
             input=program.encode(),capture_output=True,timeout=180,check=True)
        with zipfile.ZipFile(io.BytesIO(result.stdout))as archive:
            audit=json.loads(archive.read('audit.json'))
            for item in batch:
                sn=item['serial'];name=f'sn{sn:05d}.jpg'
                data=reuse[str(sn)].read_bytes()if audit[str(sn)].get('reused_research_copy')else archive.read(name)
                if hashlib.sha256(data).hexdigest()!=audit[str(sn)]['research_sha256']:
                    raise ValueError('Photo transfer hash mismatch')
                (output/name).write_bytes(data)
            manifest['files'].update(audit)
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(f'Fetched {len(manifest["files"])}/{len(plan["photos"])} current-production research photos',flush=True)


if __name__=='__main__':main()

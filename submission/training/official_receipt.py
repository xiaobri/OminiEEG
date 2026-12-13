"""Bind a finished, verified competition ZIP to the job identifier reported by the compute platform."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile


def digest(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_receipt(archive,job_id,destination):
    if not job_id or not job_id.strip():raise ValueError('Enter the actual platform job identifier')
    with archive.open('rb') as stream:archive_sha=digest(stream)
    with zipfile.ZipFile(archive) as z:
        manifest_data=z.read('submission/manifest.json')
        manifest=json.loads(manifest_data)
        cfg=json.loads(z.read('submission/model_config.json'))['datasets']
        expected=manifest['file_sha256']
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!={'submission/'+n for n in (*expected,'manifest.json')}:
            raise ValueError('Archive members differ from manifest')
        for name,h in expected.items():
            with z.open('submission/'+name) as stream:
                if digest(stream)!=h:raise ValueError(f'File hash mismatch for {name}')
        tasks = {name: task['checkpoint'] for name, task in manifest['tasks'].items()}
        if len(tasks)!=14 or len(set(tasks.values()))!=14 or tasks!={t:r['checkpoint'] for t,r in cfg.items()}:
            raise ValueError('Task mapping does not match model configuration')
        code={n:h for n,h in expected.items() if n.endswith('.py') or n in ('training/train_config.yaml','model_config.json')}
        identity=hashlib.sha256(json.dumps(code,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        result=dict(platform_job_id=job_id,archive_sha256=archive_sha,manifest_sha256=hashlib.sha256(manifest_data).hexdigest(),
                    code_and_config_sha256=identity,shared_weights=manifest['shared_weights'],shared_weights_sha256=expected[manifest['shared_weights']],
                    tasks={t:dict(checkpoint=name,sha256=expected[name]) for t,name in sorted(tasks.items())})
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and json.loads(destination.read_text())==result:return result
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path=Path(temp)/'receipt.json'
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        os.link(path,destination)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--job-id',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    write_receipt(args.archive,args.job_id,args.output)

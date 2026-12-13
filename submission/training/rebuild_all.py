"""Retrain every declared task and assemble a fresh competition ZIP from the resulting weights."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

PACKAGE = Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def train_task(session, task, downstream, gpu):
    folder = session / task
    folder.mkdir(exist_ok=True, parents=True)
    weight = folder / "model.pt"
    receipt = folder / "weight.json"
    with (folder / "task.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if weight.is_file() and receipt.is_file():
            saved = json.loads(receipt.read_text())
            if saved["task"] == task and saved["sha256"] == sha(weight) and saved["bytes"] == weight.stat().st_size:
                return
        with tempfile.TemporaryDirectory(dir=folder) as pending:
            temp = Path(pending) / "model.pt"
            command = [sys.executable, str(PACKAGE / "training/train.py"), "--task", task,
                       "--downstream-dir", str(downstream), "--work-dir", str(Path(pending) / "work"),
                       "--output", str(temp)]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONDONTWRITEBYTECODE": "1"}
            with (folder / "train.log").open("a") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            digest = sha(temp)
            os.replace(temp, weight)
            new = folder / "receipt.pending"
            new.write_text(json.dumps(dict(task=task, sha256=digest, bytes=weight.stat().st_size)) + "\n")
            new.replace(receipt)
        print(task, digest, flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downstream-dir',type=Path,required=True)
    parser.add_argument('--work-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpus',help='Comma-separated physical GPU IDs or device UUIDs. Defaults to the devices visible to PyTorch.')
    parser.add_argument('--platform-job-id',help='Job ID reported by the official compute platform')
    parser.add_argument('--platform-image',help='Exact image tag or digest displayed by the organizer for this job')
    args=parser.parse_args()
    if args.platform_image is not None:
        image=args.platform_image
        if not image or len(image)>512 or any(c.isspace() or c in "`<>" for c in image):
            parser.error('--platform-image requires one image identifier from the platform')
    if args.platform_job_id is not None and not args.platform_job_id.strip():
        parser.error('--platform-job-id requires the nonempty job ID from the platform')
    root=args.work_dir.resolve();output=args.output.resolve();downstream=args.downstream_dir.resolve()
    if PACKAGE in (root,*root.parents) or PACKAGE in (output,*output.parents) or output.exists():
        parser.error('Use an external work directory and a new output ZIP path.')
    manifest=json.loads((PACKAGE/'manifest.json').read_text())
    tasks = {name: task['checkpoint'] for name, task in manifest['tasks'].items()}
    cfg=json.loads((PACKAGE/'training/train_config.yaml').read_text())
    if len(tasks)!=14 or set(tasks)!=set(cfg['tasks']) or len(set(tasks.values()))!=14:
        raise ValueError('Invalid task-to-checkpoint mapping')
    for name,digest in manifest['file_sha256'].items():
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
            raise ValueError('Unexpected package member')
        if name not in tasks.values() and sha(PACKAGE/name)!=digest:raise ValueError(f'Package file changed: {name}')
    if args.gpus: devices=args.gpus.split(',')
    elif os.environ.get('CUDA_VISIBLE_DEVICES'):devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    else:
        import torch
        devices=list(map(str,range(torch.cuda.device_count())))
    if not devices or any(not s.strip() for s in devices) or len(set(devices))!=len(devices):
        parser.error('Choose one or more distinct CUDA devices.')
    session=root/sha(PACKAGE/'manifest.json')
    if args.platform_job_id:session=session/hashlib.sha256(args.platform_job_id.encode()).hexdigest()
    session.mkdir(parents=True,exist_ok=True)
    with (session/'rebuild.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        identity=session/'source.json'
        binding={'downstream':str(downstream),'public_release':cfg['release']}
        if args.platform_image:
            binding['platform_image']=args.platform_image
        if identity.exists() and json.loads(identity.read_text())!=binding:raise ValueError('Work directory belongs to different source data')
        identity.write_text(json.dumps(binding)+'\n')
        def worker(pair):
            gpu,assigned=pair
            for task in assigned:
                train_task(session, task, downstream, gpu)
        names=list(tasks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
            list(executor.map(worker,[(gpu,names[i::len(devices)]) for i,gpu in enumerate(devices)]))
        files={n:PACKAGE/n for n in manifest['file_sha256']}
        files.update({name:session/task/'model.pt' for task,name in tasks.items()})
        if args.platform_image:
            doc = manifest['artifacts']['documentation'][0]
            supplied_text=files[doc].read_text()
            heading='\n## 本次共享资源池作业镜像\n'
            prior,separator,old=supplied_text.partition(heading)
            if separator and old.strip()!=args.platform_image:
                parser.error('This package already declares a different official runtime image')
            runtime_readme=session/'runtime-readme.md'
            runtime_readme.write_text(prior.rstrip()+'\n'+heading+'\n'+args.platform_image+'\n')
            files[doc]=runtime_readme
        manifest['file_sha256']={name:sha(path) for name,path in sorted(files.items())}
        output.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            archive=Path(temp)/'new.zip'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
                for name in sorted((*files,'manifest.json')):
                    item=zipfile.ZipInfo('submission/'+name,date_time=(2026,11,28,0,0,0))
                    data=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode() if name=='manifest.json' else files[name].read_bytes()
                    z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
            with zipfile.ZipFile(archive) as z:
                if z.testzip() is not None:raise ValueError('ZIP integrity failure')
                for name,digest in manifest['file_sha256'].items():
                    if hashlib.sha256(z.read('submission/'+name)).hexdigest()!=digest:raise ValueError(f'ZIP hash mismatch for {name}')
            # Atomic publish without replacing a previous output, including a concurrent run.
            os.link(archive,output)
        if args.platform_job_id:
            from official_receipt import write_receipt
            write_receipt(output,args.platform_job_id,output.with_suffix('.receipt.json'))
        print(output,sha(output),flush=True)

if __name__=='__main__':main()

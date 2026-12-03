"""Cache deterministic within-window envelope planes in the training output tree."""
import fcntl
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

import envelope_spectrum
from envelope_spectrum import EnvelopeSpectrogram


def extract(task, base, info, mode, output, device):
    dest=output.parent/"envelope_cache"
    dest.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(Path(envelope_spectrum.__file__).read_bytes()).hexdigest()[:12]
    final=dest/f"{task}-{mode}-{signature}.npy"
    with final.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not final.exists():
            model=EnvelopeSpectrogram(info,mode).eval().to(device)
            raw,masks=[np.load(base/(n+".npy"),mmap_mode="r") for n in ("x","mask")]
            tmp=final.with_suffix(f".{os.getpid()}.pending")
            values=None
            with torch.no_grad():
                for i in range(0,len(raw),48):
                    sl=slice(i,i+48)
                    fields=model(torch.as_tensor(raw[sl].copy(),device=device),torch.as_tensor(masks[sl].copy(),device=device)).half().cpu().numpy()
                    if not np.isfinite(fields).all():
                        raise ValueError("Invalid nonlinear envelope features")
                    if values is None:
                        values=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float16,shape=(len(raw),*fields.shape[1:]))
                    values[sl]=fields
            values.flush()
            del values
            os.replace(tmp,final)
    return np.load(final,mmap_mode="r")

"""Rebuild the local emotion_01 CPU-FP32 checkpoint from the public training release."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

TRAINING = Path(__file__).resolve().parent
PACKAGE = TRAINING.parent
TASK = "emotion_01"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**22), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downstream-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace, output = args.work_dir.resolve(), args.output.resolve()
    if workspace == PACKAGE or PACKAGE in workspace.parents or output.exists() or PACKAGE in output.parents:
        parser.error("Use an external work directory and a new output file.")
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ["OMNIEEG_TRAIN_WORKDIR"] = str(workspace)
    sys.path.insert(0, str(PACKAGE))
    import prepare
    from domain_cpu import fit_domain
    from trajectory import averaging

    config = json.loads((TRAINING / "train_config.yaml").read_text())
    proof = json.loads((TRAINING / "development_emotion_identity.json").read_text())
    identity = proof["resume_identity"]
    if config["tasks"][TASK] != identity["config"] or config["final_seed"] != identity["seed"]:
        raise ValueError("Training recipe differs from the development run.")
    for name, digest in proof["training_sources"].items():
        if sha256(PACKAGE / name) != digest:
            raise ValueError(f"Training source changed: {name}")
    torch.set_num_threads(identity["threads"])
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.benchmark = False
    with (workspace / "cpu-training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        backbone = PACKAGE / "assets/cbramod-pretrained.pth"
        if sha256(backbone) != config["backbone_sha256"]:
            raise ValueError("Unexpected CBraMod weights")
        asset = workspace / "assets" / backbone.name
        asset.parent.mkdir(exist_ok=True)
        if not asset.exists():
            with tempfile.TemporaryDirectory(dir=asset.parent) as temp:
                copied = Path(temp) / asset.name
                shutil.copyfile(backbone, copied)
                os.link(copied, asset)
        if sha256(asset) != config["backbone_sha256"]:
            raise ValueError("Training workspace has different CBraMod weights")
        release = config["release"]
        prepare.ROOT = workspace
        prepare.DATA = args.downstream_dir.resolve() / "public-release" / release
        prepare.META = args.downstream_dir.resolve() / "public_release_metadata" / release / "public_train_window_metadata"
        prepare.prepare(TASK)
        base = workspace / "cache" / TASK
        for name, expected in proof["public_arrays"].items():
            if sha256(base / name) != expected:
                raise ValueError(f"Public training input differs: {name}")
        info = json.loads((base / "info.json").read_text())
        groups = np.load(base / "groups.npy")
        rows = np.arange(len(groups), dtype=np.int64)
        if hashlib.sha256(rows.tobytes()).hexdigest() != identity["train_rows_sha256"]:
            raise ValueError("Training row order differs")
        dest = workspace / "fit"
        dest.mkdir(exist_ok=True)
        run_file = dest / "run.json"
        if run_file.exists():
            if json.loads(run_file.read_text()).get("resume_identity") != identity:
                raise ValueError("Existing training state belongs to a different run.")
        else:
            with tempfile.TemporaryDirectory(dir=dest) as temp:
                run_copy = Path(temp) / run_file.name
                run_copy.write_text(json.dumps({"resume_identity": identity}, indent=2))
                os.link(run_copy, run_file)
        with averaging(identity["config"]["trajectory"]):
            fit_domain(TASK, identity["config"]["recipe"], base, info, rows, np.empty(0,dtype=np.int64), identity["seed"], dest)
        model = dest / "model.pt"
        obtained = sha256(model)
        if obtained != proof["checkpoint_sha256"]:
            raise ValueError(f"CPU result differs from the reference. Observed {obtained}; saved at {model}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            candidate = Path(scratch)/"model.pt"
            shutil.copyfile(model,candidate)
            os.link(candidate,output)
        print(f"{TASK} {len(rows)} public windows, {len(np.unique(groups))} people, SHA-256 {obtained}")


if __name__ == "__main__":
    main()

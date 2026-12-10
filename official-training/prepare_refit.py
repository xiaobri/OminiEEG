"""Construct a training-only source directory from the pinned v11.7 release."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


BASE_SHA256 = "5f866b4d13c6a1be588120e1655f8d10bdc661456557e39e4c1a7b62c25410c3"
TASK = "emotion_01"
BASE = {"architecture": "research/domain_rdrop__lr156_ep113", "recipe": "domain_rdrop__lr156_ep113",
        "reference_architecture": "montage", "reference_epochs": 22, "trajectory": "longtail"}
CANDIDATE = dict(BASE, architecture="research/domain_rdrop__lr171_ep180", recipe="domain_rdrop__lr171_ep180")
NOTE = """

## emotion_01 复训配置

本版使用同一 CBraMod 和单窗口情绪分类器，以种子 431 在比赛公开训练划分的所有被试上训练。
学习率倍率为 1.71，参考轮数为 22，轮数倍率为 1.80。longtail 将 40 轮扩展为 56 轮，
从第 31 轮开始累加模型参数和源数据批归一化统计量，生成一个 checkpoint。
"""


def digest(content):
    return hashlib.sha256(content).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def prepare(archive, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new directory: {destination}")
    if digest(archive.read_bytes()) != BASE_SHA256:
        raise ValueError("Base ZIP does not match the pinned v11.7 release")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        temp = Path(temporary) / "source"
        temp.mkdir()
        manifest = json.loads(source.read("submission/manifest.json"))
        expected = manifest["file_hashes"]
        names = source.namelist()
        if len(names) != len(set(names)) or set(names) != {"submission/" + n for n in [*expected, "manifest.json"]}:
            raise ValueError("Base archive inventory differs from manifest")
        weights = {r["dataset_name"]: r["checkpoint"] for r in manifest["tasks"]}
        if len(weights) != 14 or len(set(weights.values())) != 14:
            raise ValueError("Expected 14 unique participant-task checkpoints")
        for name, hash_value in expected.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unexpected archive path: {name}")
            data = source.read("submission/" + name)
            if digest(data) != hash_value:
                raise ValueError(f"Base release digest mismatch: {name}")
            if name in weights.values():
                continue
            out = temp / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        train_path = temp / "training/train_config.yaml"
        model_path = temp / "model_config.json"
        train = json.loads(train_path.read_text())
        model = json.loads(model_path.read_text())["datasets"]
        if set(train["tasks"]) != set(weights) or {name: r["checkpoint"] for name,r in model.items()} != weights:
            raise ValueError("Model, training and manifest task sets disagree")
        if train["tasks"][TASK] != BASE or model[TASK]["architecture"] != BASE["architecture"] or train["final_seed"] != 431:
            raise ValueError("Expected the v11.7 recipe and public random seed")
        train["tasks"][TASK] = CANDIDATE
        model[TASK]["architecture"] = CANDIDATE["architecture"]
        train_path.write_bytes(encode(train))
        model_path.write_bytes(encode({"datasets": model}))
        readme = temp / manifest["documentation"]
        previous_text = readme.read_text()
        old_row = f"| {TASK} | {BASE['architecture']} · longtail |"
        new_row = f"| {TASK} | {CANDIDATE['architecture']} · longtail |"
        if previous_text.count(old_row) != 1:
            raise ValueError("Expected one previous emotion_01 entry in the training table")
        readme.write_text(previous_text.replace(old_row, new_row) + NOTE)
        # rebuild_all writes the fourteen newly trained weights and their digests into
        # the final manifest. Keeping the training input weight-free prevents accidental
        # reuse of v11.7 outputs with the new model configuration.
        manifest["file_hashes"] = {n: digest((temp/n).read_bytes()) for n in expected if n not in weights.values()}
        (temp / "manifest.json").write_bytes(encode(manifest))
        temp.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.base_zip.resolve(), args.output.resolve())
    print(args.output, len(result["tasks"]), "tasks", digest((args.output / "manifest.json").read_bytes()))

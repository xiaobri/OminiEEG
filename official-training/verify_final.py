"""Verify the finalized output against the source and the platform-job training receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile


def content_hash(data):
    return hashlib.sha256(data).hexdigest()


def validate_files(archive, source, image):
    recipe = json.loads((source / "manifest.json").read_text())
    manifest = json.loads(archive.read("submission/manifest.json"))
    source_cfg = json.loads((source / "model_config.json").read_text())["datasets"]
    tasks = {r["dataset_name"]:r["checkpoint"] for r in manifest["tasks"]}
    if {k:v for k,v in recipe.items() if k != "file_hashes"} != {k:v for k,v in manifest.items() if k != "file_hashes"}:
        raise ValueError("The final task declarations differ from the training source")
    if len(tasks) != 14 or len(set(tasks.values())) != 14 or tasks != {t:r["checkpoint"] for t,r in source_cfg.items()}:
        raise ValueError("Expected 14 distinct task-to-checkpoint assignments")
    hashes = manifest["file_hashes"]
    if set(hashes) != set(recipe["file_hashes"]) | set(tasks.values()):
        raise ValueError("Final manifest lacks a required trained weight or source file")
    members = {"submission/" + n for n in [*hashes, "manifest.json"]}
    if len(archive.namelist()) != len(members) or set(archive.namelist()) != members:
        raise ValueError("Final ZIP differs from the manifest")
    readme = recipe["documentation"]
    expected_doc = ((source / readme).read_text().rstrip() + "\n\n## 本次共享资源池作业镜像\n\n" + image + "\n").encode()
    for name, sha in hashes.items():
        data = archive.read("submission/" + name)
        if content_hash(data) != sha:
            raise ValueError(f"File digest mismatch: {name}")
        if name == readme and data != expected_doc:
            raise ValueError("Official image or source documentation mismatch")
        if name in recipe["file_hashes"] and name != readme and sha != recipe["file_hashes"][name]:
            raise ValueError(f"Training code or configuration changed: {name}")
    return tasks, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--player-package", type=Path, required=True)
    args = parser.parse_args()
    args.source = args.source.resolve()
    if not args.job_id.strip() or not args.image.strip():
        parser.error("Use the job identifier and image displayed on the official resource pool.")
    supplied_receipt = json.loads(args.zip.with_suffix(".receipt.json").read_text())
    sys.path.insert(0, str(args.source / "training"))
    from official_receipt import write_receipt
    with tempfile.TemporaryDirectory() as scratch:
        computed = write_receipt(args.zip, args.job_id, Path(scratch) / "receipt.json")
    if supplied_receipt != computed:
        raise ValueError("The completed platform-job receipt differs from the final ZIP")
    args.player_package.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as archive:
        tasks, hashes = validate_files(archive, args.source, args.image)
        files = dict(hashes, **{"manifest.json": computed["manifest_sha256"]})
        if not args.player_package.exists():
            with tempfile.TemporaryDirectory(dir=args.player_package.parent) as scratch:
                pending = Path(scratch) / "player_package"
                pending.mkdir()
                for name in files:
                    dst = pending / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(archive.read("submission/" + name))
                pending.rename(args.player_package)
    actual = {p.relative_to(args.player_package).as_posix() for p in args.player_package.rglob("*") if p.is_file()}
    if actual != set(files) or any(content_hash((args.player_package / n).read_bytes()) != h for n,h in files.items()):
        raise ValueError("The COS source directory differs from the final ZIP")
    print(json.dumps({"job_id": args.job_id, "archive_sha256": computed["archive_sha256"],
                      "manifest_sha256": computed["manifest_sha256"], "code_and_config_sha256": computed["code_and_config_sha256"],
                      "task_count": len(tasks), "receipt": str(args.zip.with_suffix(".receipt.json")),
                      "cos_directory": str(args.player_package)}, indent=2))


if __name__ == "__main__":
    main()

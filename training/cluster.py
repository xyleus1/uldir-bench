"""Stage the exact HF checkpoint and check every node used by Prime RL."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from uldir.policy import MODEL, REVISION

WEIGHT_BYTES = 4_892_365_451_008
# SHA-256 over sorted (path, byte length, HF blob ID) for the pinned Hub commit.
HUB_TREE = "6c4935728e948ad02723c242aa36dc563ccd13c1f8d2acef36eca8acce8436ac"
AUXILIARY = ("chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
             "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def shared_path(name):
    value = os.environ.get(name)
    if not value or not Path(value).is_absolute():
        raise ValueError(f"set {name} to an absolute shared filesystem path")
    return Path(value).resolve()


def source_dir(cache):
    return cache / ("models--" + MODEL.replace("/", "--"))


def verify_blob(blob):
    size = blob.stat().st_size
    with blob.open("rb") as handle:
        if len(blob.name) == 64:
            digest = hashlib.file_digest(handle, "sha256")
        else:
            digest = hashlib.sha1(f"blob {size}\0".encode())
            while chunk := handle.read(4 << 20):
                digest.update(chunk)
    if digest.hexdigest() != blob.name:
        raise ValueError(f"content mismatch for cached HF blob {blob.name}")


def cache_snapshot(cache, *, verify_contents=False):
    repo = source_dir(cache)
    if not (repo / "refs/main").is_file() or (repo / "refs/main").read_text().strip() != REVISION:
        raise ValueError(f"the dedicated HF cache must resolve {MODEL} to {REVISION}; run training.cluster prepare")
    snapshot = repo / "snapshots" / REVISION
    files = sorted([*snapshot.glob("*.safetensors"), *(snapshot / name for name in AUXILIARY)])
    entries = []
    for path in files:
        blob = path.resolve(strict=True)
        if blob.parent != (repo / "blobs").resolve():
            raise ValueError(f"unexpected HF cache blob for {path.name}: {blob}")
        entries.append((path.name, blob.stat().st_size, blob.name))
    digest = hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
    if digest != HUB_TREE:
        raise ValueError(f"HF files, sizes or blob identifiers differ from the pinned revision {REVISION}")
    if verify_contents:
        for path in files:
            verify_blob(path.resolve())
    return snapshot


def converted_dir(storage):
    return storage / "converted" / REVISION


def verify_conversion(storage):
    target = converted_dir(storage) / "prime"
    if not (target / ".prime-v1").is_file():
        raise ValueError("the distributed trainer needs its sharded weight conversion; run training.cluster prepare")
    index = json.loads((target / "model.safetensors.index.json").read_text())
    if not index.get("weight_map") or not all((target / name).is_file() for name in set(index["weight_map"].values())):
        raise ValueError(f"incomplete Prime DCP input in {target}")


def prepare(cache, storage):
    import fcntl
    from huggingface_hub import snapshot_download
    from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime
    from prime_rl.trainer.models.qwen3_5.configuration_qwen3_5 import Qwen3_5MoeTextConfig
    from prime_rl.trainer.models.qwen3_5.converting_qwen3_5 import conversion_chain
    from prime_rl.utils.weights import load_state_dict, save_state_dict

    repo = source_dir(cache)
    ref = repo / "refs/main"
    base = converted_dir(storage)
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ref.exists() and ref.read_text().strip() != REVISION:
            raise ValueError("use a dedicated HF_HUB_CACHE; its current main ref names another revision")
        snapshot_download(MODEL, revision=REVISION, cache_dir=cache)
        ref.parent.mkdir(exist_ok=True)
        if not ref.exists():
            with ref.open("x") as handle:
                handle.write(REVISION)
        snapshot = cache_snapshot(cache, verify_contents=True)
        if not (base / "prime").exists():
            if shutil.disk_usage(base).free < WEIGHT_BYTES:
                raise ValueError("allow a further 4.9 TB on ULDIR_TRAIN_STORAGE for the Prime weight conversion")
            # Prime's native conversion, before scheduling any GPU time. Input tensors are mmap'd.
            config = Qwen3_5MoeTextConfig.from_pretrained(snapshot, local_files_only=True)
            with tempfile.TemporaryDirectory(dir=base, prefix=".prepare-") as tmp:
                target = Path(tmp) / "prime"
                state = apply_hf_to_prime(load_state_dict(snapshot), conversion_chain(config))
                save_state_dict(state, target)
                (target / ".prime-v1").touch()
                target.rename(base / "prime")
        verify_conversion(storage)
    return snapshot


def check_node():
    import torch

    cache_snapshot(shared_path("HF_HUB_CACHE"))
    storage = shared_path("ULDIR_TRAIN_STORAGE")
    verify_conversion(storage)
    if os.environ.get("SLURM_JOB_NUM_NODES") != "16":
        raise ValueError("the configured job requires 8 trainer nodes and 8 inference nodes")
    if torch.cuda.device_count() != 8:
        raise ValueError("expected eight assigned CUDA GPUs on this node")
    for device in range(8):
        major, _ = torch.cuda.get_device_capability(device)
        free, _ = torch.cuda.mem_get_info(device)
        if major < 9 or free < 128 * 1024**3:
            raise ValueError(f"GPU {device} needs SM90+ and at least 128 GiB free for this training layout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check-node"))
    args = parser.parse_args()
    if args.command == "check-node":
        check_node()
    else:
        print(prepare(shared_path("HF_HUB_CACHE"), shared_path("ULDIR_TRAIN_STORAGE")))


if __name__ == "__main__":
    main()

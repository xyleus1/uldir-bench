"""Stage and verify the frozen checkpoint independently of any GPU resources."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

from .policy import MODEL, PRECISION, REVISION, WEIGHT_BYTES


REGION = "us-east-2"
HUB = "https://huggingface.co"
SHARD_COUNT = 213
MANIFEST = "manifest.json"
CACHE_RECEIPT = ".uldir-cache-ready.json"
SNAPSHOT = PurePosixPath("hub", "models--" + MODEL.replace("/", "--"), "snapshots", REVISION)
INDEX = "model.safetensors.index.json"
METADATA = {INDEX, "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "vocab.json", "merges.txt", "chat_template.jinja", "LICENSE"}


def _shard_name(number):
    return f"model-{number:05d}-of-{SHARD_COUNT:05d}.safetensors"


SHARDS = {_shard_name(number) for number in range(1, SHARD_COUNT + 1)}


def _json_bytes(document):
    return (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()


def _identity():
    return {"model": MODEL, "revision": REVISION, "precision": PRECISION, "weight_bytes": WEIGHT_BYTES}


def _published_files():
    with urlopen(f"{HUB}/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=60) as response:
        metadata = json.load(response)
    if metadata["id"] != MODEL or metadata["sha"] != REVISION:
        raise RuntimeError("upstream resolved an unexpected checkpoint")
    wanted = SHARDS | METADATA
    assets = {}
    for info in metadata["siblings"]:
        name = info["rfilename"]
        if name not in wanted:
            continue
        size, lfs = info["size"], info.get("lfs")
        if type(size) is not int or size <= 0 or name in assets:
            raise RuntimeError(f"invalid upstream metadata for {name}")
        if lfs is not None:
            if lfs["size"] != size or not re.fullmatch(r"[0-9a-f]{64}", lfs["sha256"]):
                raise RuntimeError(f"invalid upstream LFS record for {name}")
            assets[name] = {"size": size, "sha256": lfs["sha256"]}
        else:
            if name in SHARDS or not re.fullmatch(r"[0-9a-f]{40}", info["blobId"]):
                raise RuntimeError(f"invalid upstream Git blob record for {name}")
            assets[name] = {"size": size, "git_blob": info["blobId"]}
    if set(assets) != wanted:
        raise RuntimeError(f"pinned checkpoint is missing files: {', '.join(sorted(wanted - set(assets)))}")
    return assets


def _validate_index(path):
    index = json.loads(path.read_bytes())
    if index["metadata"]["total_size"] != WEIGHT_BYTES or set(index["weight_map"].values()) != SHARDS:
        raise RuntimeError("pinned weight index does not describe the expected BF16 shards")


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _matches(path, asset):
    if path.stat().st_size != asset["size"]:
        return None
    if "sha256" in asset:
        digest = _sha256(path)
        return digest if digest == asset["sha256"] else None
    content = path.read_bytes()
    git_blob = sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False).hexdigest()
    return sha256(content).hexdigest() if git_blob == asset["git_blob"] else None


def _download(name, asset, directory):
    path = directory / name
    if path.is_file() and (digest := _matches(path, asset)):
        return path, digest
    path.unlink(missing_ok=True)
    partial = directory / (name + ".partial")
    url = f"{HUB}/{MODEL}/resolve/{REVISION}/{quote(name)}?download=true"
    error = None
    for _ in range(3):
        if partial.is_file() and partial.stat().st_size >= asset["size"]:
            if digest := _matches(partial, asset):
                partial.replace(path)
                return path, digest
            partial.unlink()
        command = ["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                   "--connect-timeout", "30", "--speed-time", "120", "--speed-limit", "1024",
                   "--proto", "=https", "--proto-redir", "=https", "--continue-at", "-",
                   "--output", str(partial), url]
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as caught:
            error = caught
            if caught.returncode == 33:
                partial.unlink(missing_ok=True)
            continue
        if digest := _matches(partial, asset):
            partial.replace(path)
            return path, digest
        partial.unlink()
    raise RuntimeError(f"unable to download and verify pinned file {name}") from error


def _aws(*args, capture_output=True):
    return subprocess.run(["aws", "--region", REGION, "--no-cli-pager", *args],
                          check=True, capture_output=capture_output, text=True, encoding="utf-8")


def _s3_prefix(uri):
    parsed = urlsplit(uri)
    directory = parsed.path.strip("/")
    if (parsed.scheme != "s3" or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", parsed.netloc)
            or parsed.query or parsed.fragment or not directory
            or any(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", part) for part in directory.split("/"))):
        raise ValueError("staging requires an S3 bucket and dedicated checkpoint prefix")
    return parsed.netloc, directory + "/" + REVISION


def _head(bucket, key):
    try:
        return json.loads(_aws("s3api", "head-object", "--bucket", bucket, "--key", key,
                               "--checksum-mode", "ENABLED", "--output", "json").stdout)
    except subprocess.CalledProcessError as error:
        if "(404)" in error.stderr or "(NoSuchKey)" in error.stderr:
            return None
        raise


def _check_object(head, asset):
    if not head:
        return None
    metadata = head.get("Metadata", {})
    digest = metadata.get("sha256", "")
    if (head.get("ContentLength") != asset["size"] or not head.get("ChecksumSHA256")
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or metadata.get("revision") != REVISION
            or "sha256" in asset and asset["sha256"] != digest
            or "git_blob" in asset and asset["git_blob"] != metadata.get("git-blob")):
        raise RuntimeError("existing object differs from the pinned transfer record")
    if head.get("ServerSideEncryption") not in ("AES256", "aws:kms", "aws:kms:dsse"):
        raise RuntimeError("staged checkpoint object is missing server-side encryption")
    return digest


def _stage_object(bucket, prefix, directory, name, asset):
    key = f"{prefix}/{SNAPSHOT}/{name}"
    if digest := _check_object(_head(bucket, key), asset):
        (directory / name).unlink(missing_ok=True)
        (directory / (name + ".partial")).unlink(missing_ok=True)
        return {"size": asset["size"], "sha256": digest}
    path, digest = _download(name, asset, directory)
    metadata = {"sha256": digest, "revision": REVISION}
    if "git_blob" in asset:
        metadata["git-blob"] = asset["git_blob"]
    _aws("s3", "cp", str(path), f"s3://{bucket}/{key}", "--no-progress", "--only-show-errors",
         "--checksum-algorithm", "SHA256", "--metadata", json.dumps(metadata), capture_output=False)
    if _check_object(_head(bucket, key), asset) != digest:
        raise RuntimeError(f"unable to verify the uploaded S3 object {name}")
    path.unlink()
    return {"size": asset["size"], "sha256": digest}


def _publish(bucket, key, document, directory):
    payload = _json_bytes(document)
    path = directory / MANIFEST
    path.write_bytes(payload)
    try:
        _aws("s3api", "put-object", "--bucket", bucket, "--key", key, "--body", str(path),
             "--content-type", "application/json", "--checksum-algorithm", "SHA256", "--if-none-match", "*")
    except subprocess.CalledProcessError as error:
        if "(PreconditionFailed)" not in error.stderr:
            raise
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            existing = Path(output.name)
        try:
            _aws("s3api", "get-object", "--bucket", bucket, "--key", key, str(existing))
            if existing.read_bytes() != payload:
                raise RuntimeError("existing S3 manifest disagrees with the staged checkpoint")
        finally:
            existing.unlink()


def _shard_range(value):
    if match := re.fullmatch(r"([0-9]{1,3}):([0-9]{1,3})", value):
        first, last = map(int, match.groups())
        if 1 <= first <= last <= SHARD_COUNT:
            return first, last
    raise argparse.ArgumentTypeError(f"expected FIRST:LAST within 1:{SHARD_COUNT}")


def stage(uri, directory, workers, shard_range=None):
    import fcntl

    bucket, prefix = _s3_prefix(uri)
    location = json.loads(_aws("s3api", "get-bucket-location", "--bucket", bucket, "--output", "json").stdout)
    if location.get("LocationConstraint") != REGION:
        raise ValueError(f"checkpoint bucket must be in {REGION}")
    directory = directory.resolve() / REVISION
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".stage.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assets = _published_files()
        index, _ = _download(INDEX, assets[INDEX], directory)
        _validate_index(index)
        names = sorted(assets, key=lambda name: (name in SHARDS, name))
        if shard_range is not None:
            first, last = shard_range
            # A separate worker proceeds from the high end while the full job starts at shard one.
            names = [_shard_name(number) for number in range(last, first - 1, -1)]
        records = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_stage_object, bucket, prefix, directory, name, assets[name]): name
                       for name in names}
            try:
                for future in as_completed(futures):
                    name = futures[future]
                    records[name] = future.result()
                    print(f"Verified S3 object {len(records)}/{len(names)} {name}", flush=True)
            finally:
                for future in futures:
                    future.cancel()
        if shard_range is None:
            document = {**_identity(), "snapshot": str(SNAPSHOT), "files": records}
            _publish(bucket, f"{prefix}/{MANIFEST}", document, directory)
    result = {**_identity(), "s3": f"s3://{bucket}/{prefix}/", "files": len(records),
              "bytes": sum(asset["size"] for asset in records.values())}
    if shard_range is not None:
        result.update(shard_range=shard_range, manifest_published=False)
    return result


def _cache_manifest(cache):
    raw = (cache / MANIFEST).read_bytes()
    document = json.loads(raw)
    if (any(document.get(key) != value for key, value in _identity().items())
            or document.get("snapshot") != str(SNAPSHOT) or set(document["files"]) != SHARDS | METADATA):
        raise RuntimeError("cache manifest disagrees with the pinned checkpoint")
    files = document["files"]
    if any(type(asset.get("size")) is not int or asset["size"] < 1
           or not re.fullmatch(r"[0-9a-f]{64}", asset.get("sha256", "")) for asset in files.values()):
        raise RuntimeError("cache manifest contains an invalid file record")
    return files, sha256(raw).hexdigest()


def _cache_state(snapshot, files):
    state = {}
    for name, asset in files.items():
        stat = (snapshot / name).stat()
        if stat.st_size != asset["size"]:
            raise RuntimeError(f"cache file length differs from its staged record: {name}")
        state[name] = stat.st_mtime_ns
    return sha256(_json_bytes(state)).hexdigest()


def check_cache(cache):
    files, digest = _cache_manifest(cache)
    receipt = json.loads((cache / CACHE_RECEIPT).read_bytes())
    if (any(receipt.get(key) != value for key, value in _identity().items())
            or receipt.get("manifest_sha256") != digest
            or receipt.get("cache_state") != _cache_state(cache / SNAPSHOT, files)):
        raise RuntimeError("checkpoint cache changed since its full verification")
    return receipt


def verify_cache(cache, workers):
    cache = cache.resolve(strict=True)
    ready = cache / CACHE_RECEIPT
    ready.unlink(missing_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as output:
        temp = Path(output.name)
    try:
        files, digest = _cache_manifest(cache)
        snapshot = cache / SNAPSHOT
        state = _cache_state(snapshot, files)

        def verify(item):
            name, asset = item
            if not _matches(snapshot / name, asset):
                raise RuntimeError(f"cache file differs from its staged digest: {name}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(verify, files.items()):
                pass
        _validate_index(snapshot / INDEX)
        if _cache_state(snapshot, files) != state:
            raise RuntimeError("checkpoint cache changed while verifying files")
        receipt = {**_identity(), "manifest_sha256": digest, "cache_state": state, "files": len(files),
                   "bytes": sum(asset["size"] for asset in files.values())}
        temp.write_bytes(_json_bytes(receipt))
        temp.chmod(0o644)
        temp.replace(ready)
        return receipt
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    upload = commands.add_parser("stage", help="download, verify, and publish an Ohio S3 snapshot")
    upload.add_argument("--s3", required=True, help="destination bucket and prefix before the revision suffix")
    upload.add_argument("--work-dir", required=True, type=Path, help="private disk for resumable downloads")
    upload.add_argument("--shard-range", type=_shard_range, metavar="FIRST:LAST",
                        help="upload an inclusive slice of weight shards without publishing a manifest")
    cache = commands.add_parser("verify-cache", help="hydrate and hash every file at the mounted cache root")
    cache.add_argument("--cache", required=True, type=Path, help="cache root linked to the S3 revision prefix")
    ready = commands.add_parser("check-cache", help="check that a mount presents the previously verified cache")
    ready.add_argument("--cache", required=True, type=Path)
    for command in (upload, cache):
        command.add_argument("--workers", default=4, type=int)
    args = parser.parse_args(argv)
    if hasattr(args, "workers") and not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    try:
        if args.command == "stage":
            result = stage(args.s3, args.work_dir, args.workers, args.shard_range)
        elif args.command == "verify-cache":
            result = verify_cache(args.cache, args.workers)
        else:
            result = check_cache(args.cache)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"{error.stderr or error}\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

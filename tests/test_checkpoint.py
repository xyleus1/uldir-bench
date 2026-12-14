from argparse import ArgumentTypeError
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uldir import checkpoint


class CheckpointTests(unittest.TestCase):
    def test_shard_range_rejects_unbounded_or_reversed_inputs(self):
        self.assertEqual(checkpoint._shard_range("1:213"), (1, 213))
        self.assertEqual(checkpoint._shard_range("107:107"), (107, 107))
        for value in ("0:3", "3:214", "213:107", "1:", "1-2", "107:213:214"):
            with self.subTest(value=value), self.assertRaises(ArgumentTypeError):
                checkpoint._shard_range(value)

    def test_shard_worker_uploads_only_its_slice_and_full_worker_publishes(self):
        low, high = map(checkpoint._shard_name, (212, 213))
        asset = {"size": 10, "sha256": "a" * 64}
        assets = {name: asset for name in (checkpoint.INDEX, "config.json", low, high)}
        fake_lock = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *_: None)
        bucket = SimpleNamespace(stdout=json.dumps({"LocationConstraint": checkpoint.REGION}))
        with (TemporaryDirectory() as root, patch.dict("sys.modules", {"fcntl": fake_lock}),
              patch.object(checkpoint, "_aws", return_value=bucket),
              patch.object(checkpoint, "_published_files", return_value=assets),
              patch.object(checkpoint, "_download", return_value=(Path("index"), asset["sha256"])),
              patch.object(checkpoint, "_validate_index"),
              patch.object(checkpoint, "_stage_object", return_value=asset) as upload,
              patch.object(checkpoint, "_publish") as publish):
            uri = "s3://private-bucket/uldir/checkpoints"
            sliced = checkpoint.stage(uri, Path(root), 1, (212, 213))
            self.assertEqual([call.args[3] for call in upload.call_args_list], [high, low])
            self.assertEqual(sliced["shard_range"], (212, 213))
            self.assertEqual(sliced["files"], 2)
            self.assertFalse(sliced["manifest_published"])
            publish.assert_not_called()

            upload.reset_mock()
            complete = checkpoint.stage(uri, Path(root), 1)
            self.assertEqual(complete["files"], len(assets))
            self.assertCountEqual([call.args[3] for call in upload.call_args_list], assets)
            publish.assert_called_once()
            self.assertEqual(publish.call_args.args[2]["files"], assets)

    def test_reuse_requires_matching_upstream_digest_and_s3_checksum(self):
        asset = {"size": 18, "sha256": "a" * 64}
        upstream = {"ContentLength": 18, "ServerSideEncryption": "AES256", "ChecksumSHA256": "sha256-2",
                    "Metadata": {"sha256": asset["sha256"], "revision": checkpoint.REVISION}}
        self.assertEqual(checkpoint._check_object(upstream, asset), asset["sha256"])
        for replacement in ({"ContentLength": 19}, {"ChecksumSHA256": None},
                            {"Metadata": {**upstream["Metadata"], "sha256": "b" * 64}}):
            with self.assertRaisesRegex(RuntimeError, "differs"):
                checkpoint._check_object({**upstream, **replacement}, asset)

    def test_changed_cache_invalidates_readiness_and_full_verification(self):
        shard_name = "model-00001-of-00001.safetensors"
        with (TemporaryDirectory() as root, patch.object(checkpoint, "SHARDS", {shard_name}),
              patch.object(checkpoint, "METADATA", {checkpoint.INDEX})):
            cache = Path(root)
            snapshot = cache / checkpoint.SNAPSHOT
            snapshot.mkdir(parents=True)
            shard = snapshot / shard_name
            shard.write_bytes(b"safetensors bytes")
            index = snapshot / checkpoint.INDEX
            index.write_text(json.dumps({"metadata": {"total_size": checkpoint.WEIGHT_BYTES},
                                         "weight_map": {"example.weight": shard_name}}), encoding="utf-8")
            manifest = {**checkpoint._identity(), "snapshot": str(checkpoint.SNAPSHOT), "files": {
                path.name: {"size": path.stat().st_size, "sha256": checkpoint._sha256(path)}
                for path in (shard, index)}}
            (cache / checkpoint.MANIFEST).write_bytes(checkpoint._json_bytes(manifest))
            receipt = checkpoint.verify_cache(cache, 2)
            self.assertEqual(checkpoint.check_cache(cache), receipt)
            stat = shard.stat()
            shard.write_bytes(b"corrupted weights")
            os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
            with self.assertRaisesRegex(RuntimeError, "changed since"):
                checkpoint.check_cache(cache)
            with self.assertRaisesRegex(RuntimeError, "differs from its staged digest"):
                checkpoint.verify_cache(cache, 2)
            self.assertFalse((cache / checkpoint.CACHE_RECEIPT).exists())

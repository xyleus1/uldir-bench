import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from uldir import checkpoint


class CheckpointTests(unittest.TestCase):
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

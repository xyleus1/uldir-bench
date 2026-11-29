import tempfile
import unittest
from pathlib import Path

from world.preflight import DATABASES, problems


class WorldPreflightTests(unittest.TestCase):
    def test_partial_dump_or_different_map_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sql = root / "sql"
            sql.mkdir()
            for db in DATABASES:
                (sql / (db + ".sql")).write_text("stub")
            for name in ("dbc/enUS/Map.db2", "maps/1861_16_21.map", "vmaps/1861.vmtree",
                         "mmaps/1861.mmap", "mmaps/18611621.mmtile"):
                target = root / "client-data" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"sample")
            self.assertEqual(problems(root), [])
            (sql / "bfa_world.sql").write_bytes(b"")
            (sql / "stray.sql").touch()
            tile = root / "client-data/maps/1861_16_21.map"
            tile.rename(tile.with_name("0000_16_21.map"))
            failures = "\n".join(problems(root))
            for token in ("bfa_world.sql", "stray.sql", "1861_*.map"):
                self.assertIn(token, failures)

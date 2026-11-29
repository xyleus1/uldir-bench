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
            files = ["dbc/enUS/Map.db2"]
            for map_id in (1642, 1861):
                files.extend((f"maps/{map_id}_16_21.map", f"vmaps/{map_id}.vmtree",
                              f"vmaps/{map_id}_16_21.vmtile", f"mmaps/{map_id}.mmap",
                              f"mmaps/{map_id}1621.mmtile"))
            for name in files:
                target = root / "client-data" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"sample")
            self.assertEqual(problems(root), [])
            (sql / "bfa_world.sql").write_bytes(b"")
            (sql / "stray.sql").touch()
            tile = root / "client-data/maps/1861_16_21.map"
            tile.rename(tile.with_name("0000_16_21.map"))
            outside_mesh = root / "client-data/vmaps/1642_16_21.vmtile"
            outside_mesh.write_bytes(b"")
            failures = "\n".join(problems(root))
            for token in ("bfa_world.sql", "stray.sql", "1861_*.map", "1642_*.vmtile"):
                self.assertIn(token, failures)

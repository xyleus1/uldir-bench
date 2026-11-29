import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from world import database


class DatabaseReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_verified_sql_can_be_reused_without_downloading_or_extracting(self):
        dest = self.root / "sql"
        dest.mkdir()
        files = {}
        for schema in database.SQL:
            content = schema.encode()
            (dest / (schema + ".sql")).write_bytes(content)
            files[schema] = hashlib.sha256(content).hexdigest()
        with patch.object(database, "SQL", files), patch("shutil.which", side_effect=AssertionError):
            self.assertEqual(database.prepare_base(self.root)["schemas"], files)
            (dest / "bfa_world.sql").write_text("incomplete import")
            with self.assertRaisesRegex(ValueError, "bfa_world.sql"):
                database.prepare_base(self.root)

    def test_wrong_archive_never_reaches_the_extractor(self):
        archive = self.root / "archive.rar"
        archive.write_bytes(b"incomplete download")
        with patch("shutil.which", return_value="bsdtar"), patch.object(database, "_extract") as extract:
            with self.assertRaisesRegex(ValueError, "expected"):
                database.prepare_base(self.root, archive=archive)
            extract.assert_not_called()
        self.assertEqual(list((self.root / "sql").iterdir()), [])

    def test_extra_sql_cannot_be_imported_by_upstream_entrypoint(self):
        dest = self.root / "sql"
        dest.mkdir()
        (dest / "unexpected.sql").touch()
        with self.assertRaisesRegex(ValueError, "unexpected"):
            database.prepare_base(self.root)

    def test_incomplete_update_tree_is_rejected_before_mysql_is_called(self):
        with patch.object(database, "_query") as mysql:
            with self.assertRaisesRegex(ValueError, "pinned Linux checkout"):
                database.apply_updates(self.root, ["mysql"])
            mysql.assert_not_called()

    def test_interrupted_ddl_requires_a_new_template(self):
        responses = ["", "", "2026_01_01_world.sql"]
        with patch.object(database, "update_files", return_value=[]), patch.object(database, "_query", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "interrupted while applying"):
                database.apply_updates(self.root, ["mysql"])

    @unittest.skipUnless(os.environ.get("ULDIR_TEST_MYSQL"), "needs an imported Databases2 MySQL container")
    def test_socket_binding_on_release_rows_and_stale_world(self):
        # Temporary tables shadow the fixtures in this connection. The persistent world is read-only here.
        command = ["docker", "exec", "-i", os.environ["ULDIR_TEST_MYSQL"], "mysql", "-uroot",
                   "--batch", "--skip-column-names"]
        setup = b"""
            CREATE TEMPORARY TABLE gameobject AS SELECT * FROM bfa_world.gameobject WHERE guid IN (210414501,210414502);
            CREATE TEMPORARY TABLE gameobject_template AS SELECT * FROM bfa_world.gameobject_template WHERE entry IN (291253,291252);
            CREATE TEMPORARY TABLE creature AS SELECT * FROM bfa_world.creature WHERE map=1861 AND id IN (136263,134107);
            CREATE TEMPORARY TABLE creature_template AS SELECT * FROM bfa_world.creature_template WHERE entry=136263;
            UPDATE gameobject SET ScriptName='';
            UPDATE creature SET spawnDifficulties='14,15,16,17';
        """
        script = Path(database.__file__).with_name("sockets.sql").read_bytes()
        self.assertEqual(database._query(command, "bfa_hotfixes", setup + script + script), "1\n1")
        for changed in [b"DELETE FROM gameobject WHERE guid=210414502;",
                        b"UPDATE creature SET position_z=0 WHERE id=136263;",
                        b"UPDATE gameobject SET ScriptName='custom' WHERE guid=210414501;",
                        b"DELETE FROM creature WHERE guid=210456172;"]:
            with self.subTest(changed=changed):
                untouched = b"SELECT COUNT(*) FROM gameobject WHERE ScriptName LIKE 'go_uldir_matrix%';"
                self.assertEqual(database._query(command, "bfa_hotfixes", setup + changed + script + untouched), "0\n0")


if __name__ == "__main__":
    unittest.main()

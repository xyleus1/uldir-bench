import contextlib
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from uldir import stage


class StageTests(unittest.TestCase):
    def test_frozen_launcher_selects_staged_allocation_for_its_scale(self):
        import io
        import os
        from uldir.__main__ import main
        with TemporaryDirectory() as tmp:
            private = Path(tmp)
            run = private / "deployments/test/round-2/realms.json"
            run.parent.mkdir(parents=True)
            run.touch()
            (private / "manuals").mkdir()
            actual = {}
            def evaluate(scale, dry_run, **settings):
                actual.update(scale=scale, realms=os.environ["ULDIR_REALMS"], manuals=os.environ["ULDIR_MANUALS"])
            with (patch.dict(os.environ, {"ULDIR_PRIVATE": tmp, "ULDIR_ALLOCATION": "round-2"}, clear=True),
                  patch("sys.argv", ["uldir", "run", "--scale", "test"]), patch("uldir.launch.evaluate", evaluate),
                  contextlib.redirect_stdout(io.StringIO())):
                main()
            self.assertEqual(actual, dict(scale="test", realms=str(run.resolve()), manuals=str(private.resolve() / "manuals")))

    def test_smoke_is_separate_and_scale_is_one_switch(self):
        for scale, groups in (("test", 2), ("real", 100)):
            with patch.object(stage, "_run", side_effect=AssertionError):
                result = stage.stage(scale, dry_run=True)
                self.assertEqual(result["race_seats"], 20 * groups)
                self.assertEqual(result["smoke_seats"], 1)
                smoke = stage.stage(scale, dry_run=True, smoke_only=True)
                self.assertNotIn("race_manifest", smoke)
                self.assertEqual(smoke["race_seats"], 0)
                realms = stage.stage(scale, dry_run=True, realms_only=True)
                self.assertNotIn("smoke_manifest", realms)
                self.assertEqual(realms["smoke_seats"], 0)
                self.assertFalse(realms["stage_frozen_inference"])

    def test_stage_preview_accepts_a_whole_guild_override(self):
        result = stage.stage("test", dry_run=True, guild_count=3, difficulty="mythic")
        self.assertEqual((result["guilds"], result["race_seats"], result["difficulty"]), (3, 60, "mythic"))

    def test_wrong_client_rejected_before_import(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "Data/data/data.000"
            archive.parent.mkdir(parents=True)
            retail = root / "_retail_"
            retail.mkdir()
            (retail / "Wow.exe").touch()
            info = root / ".build.info"
            for ver, active in (("8.3.7.35662", "0"), ("3.3.5.12340", "1")):
                info.write_text(f"Version!STRING:0|Active!DEC:1\n{ver}|{active}\n")
                with self.assertRaisesRegex(ValueError, "35662"):
                    stage.client_path(root, str(retail))
            info.write_text("Version!STRING:0|Active!DEC:1|Product!STRING:0\n8.3.7.35662|1|wow\n")
            with self.assertRaisesRegex(ValueError, "WoW Circle SHA-256"):
                stage.client_path(root, str(retail))
            with patch("bfa_player.client.CIRCLE_SHA256", hashlib.sha256(b"").hexdigest()):
                with self.assertRaisesRegex(ValueError, "CASC"):
                    stage.client_path(root, str(retail))
                archive.touch()
                self.assertEqual(stage.client_path(root, str(retail)), root.resolve())

    def test_opening_readiness_checks_both_guilds_together_and_requires_unique_ports(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fleet = {}
            for realm in range(2):
                journal = folder / f"realm-{realm}.log"
                journal.touch()
                players = [{"character": f"seat-{i}", "rpc_url": f"http://127.0.0.1:{8100+20*realm+i}/rpc"}
                           for i in range(20)]
                fleet[f"guild-{realm}"] = {"project": f"realm-{realm}", "realm_log": str(journal), "players": players}
            together = Barrier(2, timeout=5)

            def identity(players, guild, snapshot, fresh, timeout, client_sha256):
                self.assertTrue(fresh)
                self.assertEqual(client_sha256, stage.CIRCLE_SHA256)
                together.wait()
                return players

            with patch.object(stage, "_identity", side_effect=identity):
                receipt = stage._opening_readiness(fleet, "a" * 64)
            self.assertEqual(receipt["live_seats"], 40)
            self.assertEqual(set(receipt["identities"]), set(fleet))
            fleet["guild-0"]["players"][0]["rpc_url"] = fleet["guild-1"]["players"][0]["rpc_url"]
            with self.assertRaisesRegex(ValueError, "distinct private player RPC ports"):
                stage._opening_readiness(fleet, "a" * 64)

    def test_preserve_twenty_seats_and_explicit_proxy_items(self):
        roster, seed = stage._roster()
        self.assertEqual(len({r["account"] for r in roster}), 20)
        self.assertEqual(len({r["password"] for r in roster}), 20)
        self.assertEqual(roster[0]["character"], "Justwaitm")
        self.assertEqual([r["armor_source_seat"] for r in roster if r["armor_source_seat"] == 9],
                         [9] * 5)
        self.assertEqual(len([line for line in seed.splitlines() if "@" in line]), 20)
        for r in roster:
            self.assertEqual(len(r["password"]), 16)

    def test_private_port_binding_and_distinct_client_homes(self):
        with TemporaryDirectory() as tmp, patch.object(stage.os, "getuid", create=True, return_value=1000), \
                patch.object(stage.os, "getgid", create=True, return_value=1000):
            folder = Path(tmp)
            (folder / "subnet").write_text("198.18.1.0/28")
            roster, _ = stage._roster()
            services = stage._overlay(folder, folder / "client", roster)["services"]
            self.assertEqual(len(services["worldserver"]["ports"]), 20)
            for port in services["worldserver"]["ports"]:
                self.assertTrue(port.startswith("127.0.0.1::"))
            homes = [v["volumes"][1] for k, v in services.items() if k.startswith("player-")]
            self.assertEqual(len(set(homes)), 20)
            player_mounts = services["player-1"]["volumes"]
            self.assertTrue(player_mounts[0].endswith(":/client:ro"))
            self.assertTrue(player_mounts[2].endswith(":/client/Data:rw"))
            displays = {v["environment"]["DISPLAY"] for k,v in services.items() if k.startswith("player-")}
            self.assertEqual(len(displays), 20)
            template = stage._overlay(folder, folder / "client", roster, template=True)["services"]
            self.assertEqual(list(template), ["worldserver"])
            self.assertNotIn("ports", template["worldserver"])

    def test_resume_does_not_reimport_or_replace_positions(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            roster, _ = stage._roster()
            project = Mock(folder=folder, compose=[])
            project.name = "uldir-existing"
            (folder / "logs").mkdir()
            (folder / "logs/UldirEvents.log").touch()
            (folder / "verified").touch()
            snapshot = "a" * 64
            (folder / "smoke.lease").write_text(json.dumps({"name": project.name, "phase":"prepared",
                                                          "opening_snapshot": snapshot}))
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(stage, "_allocation", return_value=(project, False)))
                stack.enter_context(patch.object(stage, "_out", return_value="127.0.0.1:42000"))
                identity = stack.enter_context(patch.object(stage, "_identity"))
                result = stage._deploy_guild(folder, folder, folder, {"roster":roster, "opening_snapshot":snapshot},
                                             folder, "smoke", True, {})
            project.import_sql.assert_not_called()
            self.assertIn("--no-recreate", project.run.call_args.args)
            self.assertFalse(identity.call_args.args[3])
            self.assertEqual(result["players"][0]["rpc_url"], "http://127.0.0.1:42000/rpc")

    def test_populated_database_cannot_be_reimported(self):
        project = stage.Project(Path("."), Path("."), Path("existing"), {})
        with patch.object(project, "start_db"), patch.object(project, "sql", return_value="215"):
            with self.assertRaisesRegex(RuntimeError, "refusing to import"):
                project.import_sql(Path("."))

    def test_native_opening_reports_exit_without_waiting_for_receipt(self):
        dead = {"Service": "worldserver", "State": "exited", "ExitCode": 139, "Name": "uldir-test-worldserver-1"}
        other = {"Service": "mysql", "State": "running"}
        formats = (json.dumps([dead]), json.dumps(dead), "\n".join(map(json.dumps, (other, dead))))
        with TemporaryDirectory() as tmp, patch.object(stage.time, "sleep", side_effect=AssertionError):
            folder = Path(tmp)
            (folder / "native").mkdir()
            project = Mock(folder=folder)
            project.name = "uldir-test"
            for listing in formats:
                with self.subTest(listing=listing):
                    project.run.return_value.stdout = listing
                    with self.assertRaisesRegex(RuntimeError, "worldserver-1 exited with code 139") as caught:
                        stage._wait_for_opening(project)
                    self.assertIn(str(folder / "logs"), str(caught.exception))
                    self.assertEqual(project.run.call_args.args, ("ps", "--all", "--format", "json", "worldserver"))

    def test_native_opening_preserves_native_message_written_during_compose_poll(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "native").mkdir()
            project = Mock(folder=folder)

            def status(*args, **kwargs):
                (folder / "native" / "failure").write_text("opening database transaction failed\n")
                return Mock(stdout='[{"Service":"worldserver","State":"exited","ExitCode":1}]')

            project.run.side_effect = status
            with self.assertRaisesRegex(RuntimeError, "opening database transaction failed"):
                stage._wait_for_opening(project)

    def test_mythic_taloc_preserves_other_difficulties_and_guards_physical_frame(self):
        source = ("210456400\t14,15,16,17\t-17.5101\t0.185685\t0.136842\t6.28056\t"
                  "-269.164\t-256.042\t1120.57\t3.22886\t-349.704\t-255.621\t1120.95\t357.276\t49103\t90000\t0\t0")
        project = Mock()
        project.sql.side_effect = [source, "1\t0\t0\t0\t0", "210456401"]
        correction = stage._taloc(project)
        x, y, z, _ = correction["world_position"]
        self.assertAlmostEqual(x, -251.70435, places=4)
        self.assertAlmostEqual(y, -254.70086, places=4)
        self.assertAlmostEqual(z, 1120.70684, places=4)
        self.assertIn("spawnDifficulties='14,15,17'", project.sql.call_args.args[0])
        self.assertIn("WHERE ID=6552 AND MapID=1861", project.sql.call_args.args[0])
        self.assertIn("Data1=2,Data6=90500 WHERE entry=287464 AND type=11", project.sql.call_args.args[0])
        self.assertEqual(correction["route"][-1], {"action":"forward", "seconds":2.264})
        project.sql.side_effect = [source.replace("-17.5101", "-251.70435")]
        with self.assertRaisesRegex(ValueError, "geometry differs"):
            stage._taloc(project)


if __name__ == "__main__":
    unittest.main()

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from bfa_player.client import CIRCLE_SHA256
from uldir import rehearsal, stage
from uldir.realm_bridge import lease_realms


class RehearsalTests(unittest.IsolatedAsyncioTestCase):
    def test_final_pilot_and_disposable_rehearsal_are_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "capacity-dedicated"
            root.mkdir()
            path = root / "realms.json"
            config = {"allocation": root.name, "client_sha256": CIRCLE_SHA256,
                      "opening_readiness": {"live_seats": 40}, "entry_position": [1, 2, 3],
                      "guilds": {"guild-0": {}, "guild-1": {}}}
            (root / ".capacity-rehearsal").write_text(root.name + "\n")
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "disposable"):
                rehearsal._configuration(path)
            config["purpose"] = "capacity-rehearsal"
            path.write_text(json.dumps(config))
            self.assertEqual(rehearsal._configuration(path), config)
            with self.assertRaisesRegex(RuntimeError, "no fresh"):
                with lease_realms(path, 2):
                    self.fail("a rehearsal cannot be leased as a race")

    def test_stage_rehearsal_requires_explicit_two_guild_cpu_scope(self):
        with patch.dict(stage.os.environ, {"ULDIR_ALLOCATION": "capacity-test"}):
            with self.assertRaisesRegex(ValueError, "two test guilds"):
                stage.stage("test", dry_run=True, capacity_rehearsal=True)
            with self.assertRaisesRegex(ValueError, "two test guilds"):
                stage.stage("test", dry_run=True, capacity_rehearsal=True, realms_only=True, guild_count=1)
            result = stage.stage("test", dry_run=True, capacity_rehearsal=True, realms_only=True)
        self.assertEqual((result["purpose"], result["race_seats"], result["smoke_seats"]),
                         ("capacity-rehearsal", 40, 0))

    def test_native_evidence_requires_each_seat_and_a_full_tick_window(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "realm.log"
            log.touch()
            bridge = Mock(guild="guild-0", log=log, characters=("one", "two"))
            entry = rehearsal._log_offset(log)
            with log.open("a", encoding="utf-8") as stream:
                stream.write('ULDIR_PLAYER {"character":"one","instance":1,"map":1861,"difficulty":16}\n')
            with self.assertRaisesRegex(RuntimeError, "all twenty players"):
                rehearsal._native_instance(bridge, entry)
            with log.open("a", encoding="utf-8") as stream:
                stream.write('ULDIR_PLAYER {"character":"two","instance":1,"map":1861,"difficulty":16}\n')
            self.assertEqual(rehearsal._native_instance(bridge, entry), 1)
            work = rehearsal._log_offset(log)
            with log.open("a", encoding="utf-8") as stream:
                stream.write('ULDIR_TICK {"instance":2,"elapsed_ms":10000,"ticks":1000,"max_ms":25}\n' * 180)
                stream.write('ULDIR_TICK {"instance":1,"elapsed_ms":10000,"ticks":1000,"max_ms":25}\n')
            with self.assertRaisesRegex(RuntimeError, "do not cover"):
                rehearsal._native_ticks(bridge, work, 1, 1800)
            with log.open("a", encoding="utf-8") as stream:
                stream.write('ULDIR_TICK {"instance":1,"elapsed_ms":10000,"ticks":1000,"max_ms":25}\n' * 179)
            self.assertEqual(rehearsal._native_ticks(bridge, work, 1, 1800)["samples"], 180000)

    def test_safe_entrance_pacing_turns_before_leaving_the_floor(self):
        state = {"map": 1861, "difficulty": 16, "alive": True, "position": {"x": 1, "y": 0, "z": 0}, "facing": 0}
        self.assertEqual(rehearsal._direction(state, [0, 0, 0]), "forward")
        state["position"]["x"] = 3
        self.assertEqual(rehearsal._direction(state, [0, 0, 0]), "backward")
        state["position"]["z"] = -10
        with self.assertRaisesRegex(RuntimeError, "left the safe Mythic entrance"):
            rehearsal._direction(state, [0, 0, 0])

    async def test_pacing_alternates_input_under_instance_coordinate_restrictions(self):
        bridge = Mock(guild="guild-0", players=[Mock(character="seat")])
        bridge.observe = AsyncMock(return_value={"state": {"map": 1861, "difficulty": 16, "alive": True}})
        result = {"map": 1861, "difficulty": 16, "alive": True, "position": None, "observed_displacement": False,
                  "observed_movement": True, "estimated_travel_yards": 1.4}
        with patch.object(rehearsal, "_action", return_value=result) as action:
            first = await rehearsal._pace(bridge, 0, [0, 0, 1120], 0, 0)
            second = await rehearsal._pace(bridge, 0, [0, 0, 1120], 1, first["estimated_directional_offset_yards"])
        self.assertEqual([call.args[-1] for call in action.call_args_list], ["move.forward(0.200)", "move.backward(0.311)"])
        self.assertEqual(second["estimated_directional_offset_yards"], 0)
        self.assertEqual(first["method"], "client_speed")
        self.assertIsNone(first["position"])
        result["estimated_travel_yards"] = 8
        with patch.object(rehearsal, "_action", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "estimated directional drift"):
                await rehearsal._pace(bridge, 0, [0, 0, 1120], 0, 0)

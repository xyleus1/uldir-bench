import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "havencore"
PIN = "4f48340b9b0c2db96ba21e5297d8dd342da1a1b8"
ENCOUNTERS = Path("src/server/scripts/Zandalar/Uldir")


@unittest.skipUnless((UPSTREAM / ".git").exists(), "Initialize upstream/havencore first")
class WorldSourceTests(unittest.TestCase):
    def test_patch_against_pinned_source(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            files = [Path("src/server/game/Instances/InstanceScript.cpp"),
                     Path("src/server/worldserver/worldserver.conf.dist")]
            files.extend(ENCOUNTERS / name for name in ("boss_ghuun.cpp", "instance_uldir.cpp", "uldir.h"))
            for relative in files:
                contents = subprocess.check_output(["git", "show", f"{PIN}:{relative.as_posix()}"], cwd=UPSTREAM)
                target = tree / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", ROOT / "world/havencore.patch"],
                           check=True, cwd=tree)
            self.assertIn("ULDIR_EVENT", (tree / ENCOUNTERS / "instance_uldir.cpp").read_text())
            source = (tree / ENCOUNTERS / "boss_ghuun.cpp").read_text()
            fixed = source.split("struct boss_ghuun : public BossAI", 1)[1].split("struct npc_power_matrix", 1)[0]
            mobile = source.split("struct boss_ghuun_non_static : public BossAI", 1)[1].split("struct npc_matrix_surge", 1)[0]
            # The release supplies only the fixed spawn. Loading the second AI must
            # preserve the active encounter until a wipe or an actual phase-two kill.
            transition = fixed.split("case ACTION_INIT_PHASE_TWO:", 1)[1].split("case ACTION_MOBILE_WIPED:", 1)[0]
            self.assertIn("SummonCreature(NPC_GHUUN_NON_STATIC", transition)
            self.assertNotIn("DespawnOrUnsummon", transition)
            reset = mobile.split("void Reset() override", 1)[1].split("void JustEngagedWith", 1)[0]
            self.assertNotIn("BossAI::Reset()", reset)
            self.assertNotIn("SetBossState", reset)
            evade = fixed.split("void EnterEvadeMode", 1)[1].split("void JustDied", 1)[0]
            self.assertIn("ResetGhuunRoom(me);", evade)
            self.assertIn("_DespawnAtEvade(Seconds(5));", evade)
            self.assertIn("DoAction(ACTION_MOBILE_WIPED)", mobile)
            self.assertNotIn("_JustDied();", fixed)
            self.assertEqual(mobile.count("_JustDied();"), 1)
            self.assertIn("DoAction(ACTION_MOBILE_DIED)", mobile.split("void JustDied", 1)[1])
            if compiler := shutil.which("c++"):
                binary = tree / "check_relay"
                subprocess.run([compiler, "-std=c++17", "-I", tree / ENCOUNTERS,
                                ROOT / "world/check_relay.cpp", "-o", binary], check=True)
                subprocess.run([binary], check=True)

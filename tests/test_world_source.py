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
            if compiler := shutil.which("c++"):
                binary = tree / "check_relay"
                subprocess.run([compiler, "-std=c++17", "-I", tree / ENCOUNTERS,
                                ROOT / "world/check_relay.cpp", "-o", binary], check=True)
                subprocess.run([binary], check=True)

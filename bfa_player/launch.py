"""Lay out the read-only client and each seat's private Wine and game settings."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def link_once(source, dest):
    if dest.is_symlink() and dest.resolve() == source.resolve():
        return
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"existing seat file conflicts with the supplied game: {dest.name}")
    dest.symlink_to(source, target_is_directory=source.is_dir())


def prepare(source, seat, addon, realm):
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", realm):
        raise ValueError("invalid private realm host")
    retail = source / "_retail_" if (source / "_retail_" / "Wow.exe").is_file() else source
    if not (retail / "Wow.exe").is_file() or not any((d / "Data").is_dir() for d in (retail, source)):
        raise ValueError("private client must contain Windows Wow.exe and the matching Data directory")
    root = seat / "game"
    game = root / "_retail_" if retail != source else root
    game.mkdir(parents=True, exist_ok=True)
    if retail != source:
        for name in ("Data", ".build.info", ".product.db"):
            if (source / name).exists():
                link_once(source / name, root / name)
    private = {"wtf", "errors", "logs", "screenshots", "cache", "interface"}
    for f in retail.iterdir():
        if f.name.lower() not in private:
            link_once(f, game / f.name)
    for name in ("WTF", "Errors", "Logs", "Screenshots", "Cache", "Interface/AddOns"):
        (game / name).mkdir(parents=True, exist_ok=True)
    dest = game / "Interface/AddOns/UldirPlayer"
    shutil.copytree(addon, dest, dirs_exist_ok=True)
    # Reuse UI bindings and layout, and ensure login always targets the private realm.
    cfg = game / "WTF/Config.wtf"
    lines = cfg.read_text(encoding="utf-8-sig").splitlines() if cfg.exists() else []
    settings = {
        "portal": realm,
        "textLocale": "enUS",
        "audioLocale": "enUS",
        "gxWindow": "1",
        "gxMaximize": "1",
        "gxResolution": "1024x768",
        "gxApi": "D3D11",
        "Sound_EnableAllSound": "0",
        "maxFPS": "30",
        "maxFPSBk": "30",
        "autoLootDefault": "1",
        "autoInteract": "1",
        "nameplateShowEnemies": "1",
    }
    lines = [
        line
        for line in lines
        if not any(line.casefold().startswith("set " + k.lower() + " ") for k in settings)
    ]
    lines.extend(f'SET {k} "{v}"' for k, v in settings.items())
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return game / "Wow.exe"


def main():
    seat = Path("/seat")
    os.environ.update(
        HOME=str(seat / "home"),
        WINEPREFIX=str(seat / "prefix"),
        DISPLAY=os.environ.get("DISPLAY", ":42"),
        TZ="UTC",
    )
    Path(os.environ["HOME"]).mkdir(exist_ok=True)
    exe = prepare(
        Path("/client"),
        seat,
        Path(__file__).parent / "UldirPlayer",
        os.environ.get("BFA_REALM", "127.0.0.1"),
    )
    display = subprocess.Popen(
        ["Xvfb", os.environ["DISPLAY"], "-screen", "0", "1024x768x24", "-nolisten", "tcp"]
    )
    try:
        for _ in range(100):
            if display.poll() is not None:
                raise RuntimeError("private X display exited")
            if (
                subprocess.run(
                    ["xdpyinfo"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                ).returncode
                == 0
            ):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("private X display unavailable")
        subprocess.run(["python", "-m", "bfa_player.daemon", "--exe", str(exe)], check=True)
    finally:
        display.terminate()
        display.wait(timeout=5)


if __name__ == "__main__":
    main()

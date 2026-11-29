#!/usr/bin/env python3
"""Sign in an already-open, dedicated game window using its ordinary login screens."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unicodedata


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def locate(rows, text):
    """Locate a label within one OCR line. Reject ambiguous player names."""
    target = normalized(text)
    lines = {}
    for row in rows:
        if row["level"] == "5" and normalized(row["text"]):
            key = tuple(row[k] for k in ("block_num", "par_num", "line_num"))
            lines.setdefault(key, []).append(row)
    matches = []
    for line in lines.values():
        for start in range(len(line)):
            phrase = ""
            for end in range(start, len(line)):
                phrase += normalized(line[end]["text"])
                if phrase == target:
                    a, b = line[start], line[end]
                    x = (int(a["left"]) + int(b["left"]) + int(b["width"])) // 2
                    y = int(a["top"]) + int(a["height"]) // 2
                    matches.append((x, y))
                    break
                if not target.startswith(phrase):
                    break
    return matches[0] if len(matches) == 1 else None


def screen():
    capture = subprocess.run(["import", "-window", "root", "-depth", "8", "png:-"],
                             capture_output=True, check=True, timeout=10)
    ocr = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
                         input=capture.stdout, capture_output=True, check=True, timeout=15)
    return list(csv.DictReader(io.StringIO(ocr.stdout.decode()), delimiter="\t"))


def input_command(*args, data=None):
    subprocess.run(["xdotool", *map(str, args)], input=data, check=True, timeout=15)


def click(point):
    input_command("mousemove", "--sync", *point, "click", "1")


def overwrite(value):
    input_command("key", "ctrl+a")
    # Keep login fields out of command lines and diagnostic output.
    input_command("type", "--clearmodifiers", "--file", "-", data=value.encode("utf-8"))


def login(credentials, timeout=180):
    account, password, character = (credentials[k] for k in ("account", "password", "character"))
    if not all(isinstance(v, str) and v and not any(ord(c) < 32 for c in v)
               for v in (account, password, character)):
        raise ValueError("invalid ordinary game login configuration")
    deadline = time.monotonic() + timeout
    submitted = False
    while time.monotonic() < deadline:
        rows = screen()
        enter = locate(rows, "Enter World")
        if enter:
            choice = locate(rows, character)
            if choice:
                click(choice)
                click(enter)
                return
            # OCR often transliterates accented names. Staging has counted the
            # account's characters; the live SDK still verifies the exact name.
            if credentials.get("sole_character") is True:
                click(enter)
                return
        elif not submitted and locate(rows, "Password"):
            # Fresh seat prefixes use the enUS login form with username first.
            # WoW initially focuses the account box; Tab selects the password box.
            account_box = next((m for label in ("E-mail", "Account Name", "Email or Phone", "Email Address")
                                if (m := locate(rows, label))), None)
            if account_box:
                x, y = account_box
                click((x, y + 20))
                overwrite(account)
                input_command("key", "Tab")
                overwrite(password)
                input_command("key", "Return")
                submitted = True
        time.sleep(1)
    raise RuntimeError("ordinary login did not reach the named character on the English character-select screen")


def main():
    if not os.environ.get("DISPLAY"):
        sys.exit("the login helper needs the seat's private X display")
    with Path(os.environ["ULDIR_LOGIN_FILE"]).open(encoding="utf-8") as f:
        credentials = json.load(f)
    login(credentials)


if __name__ == "__main__":
    main()

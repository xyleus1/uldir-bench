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
        if row["level"] != "5":
            continue
        word = normalized(row["text"])
        if word:
            key = (row["block_num"], row["par_num"], row["line_num"])
            lines.setdefault(key, []).append((word, row))
    matches = []
    for words in lines.values():
        for start, (_, first) in enumerate(words):
            phrase = ""
            for end in range(start, len(words)):
                word, last = words[end]
                phrase += word
                if phrase == target:
                    x = (int(first["left"]) + int(last["left"]) + int(last["width"])) // 2
                    y = int(first["top"]) + int(first["height"]) // 2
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


def circle_password():
    # The Circle login labels need the center region of the private display enlarged.
    capture = subprocess.run(["import", "-window", "root", "png:-"],
                             capture_output=True, check=True, timeout=10)
    crop = subprocess.run(["convert", "png:-", "-crop", "500x360+260+240", "-resize", "200%",
                           "-colorspace", "gray", "-contrast-stretch", "3%x8%", "png:-"],
                          input=capture.stdout, capture_output=True, check=True, timeout=10)
    ocr = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
                         input=crop.stdout, capture_output=True, check=True, timeout=15)
    rows = list(csv.DictReader(io.StringIO(ocr.stdout.decode()), delimiter="\t"))
    label = locate(rows, "Password")
    if label and locate(rows, "Login"):
        x, y = 260 + label[0] // 2, 240 + label[1] // 2 + 22
        if 450 < x < 600 and 445 < y < 500:
            return x, y
    return None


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
        elif not submitted:
            account_box = None
            if locate(rows, "Password"):
                account_box = next((m for label in ("E-mail", "Account Name", "Email or Phone", "Email Address")
                                    if (m := locate(rows, label))), None)
            if account_box:
                x, y = account_box
                click((x, y + 20))
            elif password_field := circle_password():
                click(password_field)
                input_command("key", "shift+Tab")
            else:
                time.sleep(1)
                continue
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
    login(credentials, timeout=int(os.environ.get("ULDIR_LOGIN_SECONDS", "180")))


if __name__ == "__main__":
    main()

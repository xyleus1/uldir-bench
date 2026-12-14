"""Read the addon panel through X11 and send ordinary input on one private display."""

import json
import os
import subprocess
import threading
import time


def word(rgb, x, y):
    value = 0
    for dx in (0, 2, 4):
        r, g, b = rgb[x + dx, y]
        value = (value << 3) | ((r > 127) << 2) | ((g > 127) << 1) | (b > 127)
    if not value & 1:
        raise ValueError("missing pixel delimiter")
    return value >> 1


def read_frame(image, origin):
    x, y = origin
    pixels = image.load()

    def byte(index):
        return word(pixels, x + index % 64 * 6, y + index // 64 * 2)

    try:
        if bytes(byte(i) for i in range(3)) != b"UB8":
            return None
        size = byte(3) * 256 + byte(4)
        if not 1 <= size <= 2041:
            return None
        expected = (byte(5), byte(6))
        body = bytes(byte(i) for i in range(7, size + 7))
        checksum = rolling_checksum = 0
        for value in body:
            checksum = (checksum + value) % 255
            rolling_checksum = (rolling_checksum + checksum) % 255
        if (checksum, rolling_checksum) != expected:
            return None
        return json.loads(body)
    except (IndexError, ValueError):
        return None


class Display:
    def __init__(self, name):
        self.env = {**os.environ, "DISPLAY": name}
        self.name = name
        self.input_lock = threading.RLock()
        self.origin = (1, 1)

    def frames(self):
        import mss
        from PIL import Image

        with mss.mss(display=self.name) as screen:
            last_search = 0.0
            while True:
                raw = screen.grab({"left": 0, "top": 0, "width": 512, "height": 288})
                image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                frame = read_frame(image, self.origin)
                # Window decoration may move the upper-left game viewport on first login.
                if frame is None and time.monotonic() - last_search > 1:
                    last_search = time.monotonic()
                    for y in range(224):
                        for x in range(0, 96):
                            if (frame := read_frame(image, (x, y))) is not None:
                                self.origin = x, y
                                break
                        if frame is not None:
                            break
                if frame is not None:
                    yield frame
                time.sleep(0.025)

    def run(self, *args):
        with self.input_lock:
            subprocess.run(
                ["xdotool", *args],
                env=self.env,
                check=True,
                timeout=4,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def command(self, line):
        if len(line.encode("utf-8")) > 245 or any(ord(c) < 32 for c in line):
            raise ValueError("invalid chat command length or control character")
        with self.input_lock:
            self.run("key", "Return")
            self.run("type", "--clearmodifiers", "--delay", "1", "--", line)
            self.run("key", "Return")

    def hold(self, key, seconds):
        with self.input_lock:
            self.run("keydown", key)
            try:
                time.sleep(seconds)
            finally:
                self.run("keyup", key)

    def point(self, x, y, viewport, button=None):
        width, height = viewport
        if not (0 < width <= 1024 and 0 < height <= 768):
            raise ValueError("game viewport is outside the private display")
        # The addon header locates the viewport even in a decorated window.
        px = max(0, self.origin[0] - 1) + round(x * (width - 1) / 100)
        py = max(0, self.origin[1] - 1) + round(y * (height - 1) / 100)
        with self.input_lock:
            self.run("mousemove", str(px), str(py))
            if button is not None:
                self.run("click", str(button))

#!/usr/bin/env python3
"""Test pictures for the simulated scene (adb `scene`, `stage`): the Glass controls over any
scene without a camera, on the emulator or the phone.

    python3 -m venv venv && ./venv/bin/pip install numpy pillow
    ./venv/bin/python tools/glassscene/scenes.py out/          # neon, sunset, forest, snow, night
    adb -s emulator-5554 shell mkdir -p /sdcard/Android/data/com.authrec/files
    adb -s emulator-5554 push out/. /sdcard/Android/data/com.authrec/files/
    adb -s emulator-5554 shell am start -n com.authrec/.CameraActivity --es codec HEVC_8 \
        --es scene neon.jpg --ez stage true --ei turn 0        # turn 90: upright

`stage` shuts the camera for as long as the app runs (force-stop it to get the camera back);
without it the picture replaces the camera's image while the camera keeps running (the phone).
Any JPEG or PNG works as a scene; these are smooth fields of colour with a few lights, which is
what shows how the controls' rims take up the scene. Close panels with taps, not the back key
(it leaves the app). What the glass costs the GPU is measured on the phone with the camera
running: `--ez glasstiming true`.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1600, 1200
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
x, y = xx / W, yy / H


def field(top, bottom, spots, grain=0.012):
    """A vertical gradient with round lights: (x, y, radius, colour, strength), positions 0..1."""
    img = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        img[..., c] = top[c] + (bottom[c] - top[c]) * y
    for sx, sy, r, col, k in spots:
        g = np.exp(-(((x - sx) * W / H) ** 2 + (y - sy) ** 2) / (2 * r * r))[..., None]
        img = img + (np.array(col, np.float32) - img) * np.clip(g * k, 0, 1)
    img += rng.normal(0, grain, img.shape)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


SCENES = {
    # Magenta on the left, cyan on the right, dark between: an LED-lit room.
    'neon': lambda: field((0.05, 0.02, 0.10), (0.02, 0.01, 0.05), [
        (0.12, 0.45, 0.22, (1.0, 0.15, 0.75), 1.0), (0.9, 0.4, 0.25, (0.1, 0.85, 1.0), 1.0),
        (0.5, 0.9, 0.18, (0.5, 0.2, 1.0), 0.7), (0.5, 0.3, 0.05, (1, 1, 1), 0.6)]),
    # A low orange sun under a teal sky, dark ground.
    'sunset': lambda: field((0.10, 0.28, 0.42), (0.95, 0.45, 0.15), [
        (0.25, 0.62, 0.10, (1.0, 0.9, 0.6), 1.2), (0.25, 0.62, 0.3, (1.0, 0.5, 0.15), 0.6),
        (0.5, 1.05, 0.22, (0.03, 0.03, 0.05), 1.3)]),
    # Greens with a bright gap of sky.
    'forest': lambda: field((0.10, 0.30, 0.08), (0.03, 0.12, 0.04), [
        (0.8, 0.12, 0.16, (0.85, 0.95, 1.0), 1.0), (0.3, 0.5, 0.25, (0.25, 0.55, 0.12), 0.8),
        (0.65, 0.75, 0.2, (0.5, 0.6, 0.1), 0.6)]),
    # Nearly white: do white labels stay readable?
    'snow': lambda: field((0.92, 0.95, 1.0), (0.80, 0.86, 0.95), [
        (0.7, 0.7, 0.3, (0.55, 0.68, 0.9), 0.7), (0.2, 0.2, 0.2, (1, 1, 0.97), 0.8)], grain=0.006),
    # Nearly black with two small lights: nothing to reflect.
    'night': lambda: field((0.012, 0.012, 0.02), (0.006, 0.006, 0.01), [
        (0.78, 0.3, 0.035, (1.0, 0.75, 0.4), 1.0), (0.2, 0.6, 0.02, (0.4, 0.6, 1.0), 0.9)], grain=0.008),
}

if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    out.mkdir(parents=True, exist_ok=True)
    for name, make in SCENES.items():
        make().save(out / f'{name}.jpg', quality=92)
        print(out / f'{name}.jpg')

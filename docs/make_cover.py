"""Textless cover: a small GPU card carrying an agent that holds a clock, with day and night globes.

    python3 docs/make_cover.py       # writes docs/devto-cover.<hash>.jpg and docs/builder-cover.<hash>.jpg
"""

import hashlib
import math
import pathlib

from PIL import Image, ImageDraw

SURFACE = (26, 26, 25)
TILE = (40, 40, 38)
RULE = (58, 58, 55)
PAPER = (236, 233, 222)
MUTED = (128, 127, 120)
BLUE = (57, 135, 229)
ORANGE = (217, 89, 38)
GREEN = (46, 125, 82)
GREEN_D = (32, 92, 60)

S = 2  # draw at 2x, then downsample
OUT = pathlib.Path(__file__).parent


def scene(w, h):
    img = Image.new("RGB", (w * S, h * S), SURFACE)
    d = ImageDraw.Draw(img)
    cx, cy = w * S // 2, h * S // 2
    u = h * S / 578  # unit scales with the height

    def R(x0, y0, x1, y1):
        return [cx + x0 * u, cy + y0 * u, cx + x1 * u, cy + y1 * u]

    # faint grid
    for x in range(0, w * S, int(46 * u)):
        d.line([x, 0, x, h * S], fill=(31, 31, 30), width=1)
    for y in range(0, h * S, int(46 * u)):
        d.line([0, y, w * S, y], fill=(31, 31, 30), width=1)

    # GPU card: board, fan, bracket, gold contacts
    d.rounded_rectangle(R(-330, 70, 150, 190), radius=14 * u, fill=GREEN)
    d.rectangle(R(150, 60, 172, 200), fill=MUTED)
    for i in range(14):
        x = -300 + i * 20
        d.rectangle(R(x, 190, x + 12, 206), fill=(201, 162, 39))
    d.ellipse(R(-110, 82, -10, 178), fill=GREEN_D)
    d.ellipse(R(-96, 96, -24, 164), fill=TILE)
    for k in range(6):
        a = k * math.pi / 3
        x1, y1 = -60 + 34 * math.cos(a), 130 + 34 * math.sin(a)
        d.line(R(-60, 130, x1, y1), fill=MUTED, width=int(6 * u))
    d.ellipse(R(-70, 120, -50, 140), fill=PAPER)
    for i in range(4):
        d.rectangle(R(-300 + i * 44, 100, -268 + i * 44, 132), fill=(24, 60, 42))
    d.rectangle(R(30, 96, 120, 160), fill=(24, 60, 42))

    # agent standing on the card
    d.rounded_rectangle(R(-260, -60, -160, 66), radius=22 * u, fill=PAPER)  # body
    d.rounded_rectangle(R(-280, -170, -140, -70), radius=30 * u, fill=PAPER)  # head
    d.rounded_rectangle(R(-262, -148, -158, -92), radius=18 * u, fill=SURFACE)  # face
    d.ellipse(R(-240, -130, -222, -112), fill=BLUE)
    d.ellipse(R(-196, -130, -178, -112), fill=BLUE)
    d.line(R(-210, -170, -210, -200), fill=PAPER, width=int(6 * u))
    d.ellipse(R(-222, -214, -198, -190), fill=ORANGE)
    d.line(R(-160, -20, -90, -70), fill=PAPER, width=int(16 * u))  # arm to the clock

    # clock held up, no numerals
    d.ellipse(R(-110, -190, 70, -10), fill=PAPER, outline=ORANGE, width=int(10 * u))
    for k in range(12):
        a = k * math.pi / 6
        r0, r1 = (64, 78) if k % 3 else (56, 78)
        d.line(R(-20 + r0 * math.cos(a), -100 + r0 * math.sin(a),
                 -20 + r1 * math.cos(a), -100 + r1 * math.sin(a)), fill=SURFACE, width=int(5 * u))
    d.line(R(-20, -100, -20 + 42 * math.cos(-2.2), -100 + 42 * math.sin(-2.2)), fill=SURFACE, width=int(9 * u))
    d.line(R(-20, -100, -20 + 62 * math.cos(-0.5), -100 + 62 * math.sin(-0.5)), fill=SURFACE, width=int(6 * u))
    d.ellipse(R(-28, -108, -12, -92), fill=ORANGE)

    # two globes: day and night, joined by an arc
    def globe(x, y, r, day):
        d.ellipse(R(x - r, y - r, x + r, y + r), fill=BLUE if day else (30, 52, 90))
        d.pieslice(R(x - r, y - r, x + r, y + r), 90, 270, fill=(30, 52, 90) if day else BLUE)
        for t in (-0.45, 0, 0.45):
            d.line(R(x - r * math.cos(math.asin(t)), y + r * t, x + r * math.cos(math.asin(t)), y + r * t),
                   fill=SURFACE, width=int(3 * u))
        d.ellipse(R(x - r * 0.4, y - r, x + r * 0.4, y + r), outline=SURFACE, width=int(3 * u))
        d.ellipse(R(x - r, y - r, x + r, y + r), outline=PAPER, width=int(4 * u))
        if day:
            d.ellipse(R(x + r * 0.7, y - r * 1.25, x + r * 1.15, y - r * 0.8), fill=ORANGE)
        else:
            d.ellipse(R(x + r * 0.7, y - r * 1.25, x + r * 1.15, y - r * 0.8), fill=PAPER)
            d.ellipse(R(x + r * 0.82, y - r * 1.32, x + r * 1.27, y - r * 0.87), fill=SURFACE)

    globe(300, -70, 70, True)
    globe(470, 70, 70, False)
    d.arc(R(300, -70, 470 + 140, 70 + 140), 180, 270, fill=MUTED, width=int(4 * u))
    d.arc(R(230, -140, 470, 70), 270, 360, fill=ORANGE, width=int(5 * u))

    # dotted link from clock to the globes
    for i in range(7):
        x = 90 + i * 22
        d.ellipse(R(x, -104, x + 8, -96), fill=MUTED)

    return img.resize((w, h), Image.LANCZOS)


for name, size in (("devto-cover", (1376, 578)), ("builder-cover", (1200, 675))):
    img = scene(*size)
    tmp = OUT / f"{name}.jpg"
    img.save(tmp, quality=90)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]
    final = OUT / f"{name}.{h}.jpg"
    tmp.rename(final)
    print(final, size)

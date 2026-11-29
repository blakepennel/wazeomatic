"""Read Waze's report pins from a screenshot of the real app.

Waze draws its map, and the report pins on it, on a GL surface: the accessibility tree has no node for a pin
(docs/waze-coverage.md, "What real Waze exposes"). What a screenshot does show is the pin itself: a filled
disc in the colour of the report category with a white rim and a speech-bubble tail, and the category icon
inside. This module finds those discs and names the category from the disc colour and the icon.

The phone twin is WazeVision.kt (android/detector): the same steps and thresholds, and the unit tests on both
sides draw the same synthetic pins and expect the same numbers. Both search a copy of the screen made two times
smaller (``screen_pins``) in which a block is white when any of its pixels is, so the thin rim survives.

The reader is read only. It looks at pixels; it never taps, and it keeps no screenshot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

try:  # cv2 is a dependency of the training side; the reader degrades to "no pins" without it
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

WHITE_MIN = 236          # a rim pixel: every channel at least this
# disc radius in px on a screen whose short side is 1080 px; scaled by the short side / 1080, so a landscape
# screenshot (2400 x 1080) gets the same window as a portrait one: Waze draws a pin at a fixed size in dp
MIN_R, MAX_R = 18, 80
MIN_FILL = 0.72          # disc area / circle area: a disc, not a letter or a road gap
MIN_RIM = 0.55           # share of a thin ring just outside the disc that is white
MIN_SAT = 90             # median HSV saturation of the disc: a coloured fill, not grey map
ICON_RED = 0.12          # share of red pixels in the middle of a yellow disc: a red vehicle icon
MIN_BAND_PX = 20         # coloured pixels needed in the band just inside the rim
TOP_FRAC = 0.04          # screen_pins skips this share of the rows at the top: the status bar
FACTOR = 2               # screen_pins searches a copy this many times smaller in each direction
# seconds between two pin screenshots (waze_pins_s, --waze-pins): Android refuses two less than about a second
# apart, and the phone's setting stops at 60
MIN_PINS_S, MAX_PINS_S = 1.0, 60.0

# Disc colour to category, from the pins seen on real Waze 5.28 (each one opened to read its card):
#   orange disc, barrier icon           -> "Closed turn" (a closure, not a hazard)
#   yellow disc, dark icon              -> "Pothole" (pothole icon) or a plain warning triangle
#   yellow disc, red vehicle icon       -> a hazard whose card was not read (night, few samples)
# Other colours have not been seen yet and stay unclassified.
FILL_KIND = {"orange": "closure", "yellow": "hazard"}

# Pin category to the hazard key it stands for when waze_pin_skip is on: only a category one Waze alert covers
# whole (police, crash, traffic, bad weather; waze_reader._same_report) and whose colour cards confirmed. A hazard
# pin does not say which hazard, and a closure is not one. Twin of WazeVision.PIN_KEY.
PIN_KEY: dict[str, str] = {}


@dataclass
class Pin:
    x: int
    y: int
    r: int
    fill: str                        # colour family of the disc: yellow, red, orange, blue, green, purple, pink
    hsv: tuple[int, int, int]        # median hue/sat/val of the disc
    kind: str | None = None          # category once classified (hazard key family), None if unknown
    score: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def icon(self) -> str | None:
        return self.extra.get("icon")

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "r": self.r, "fill": self.fill, "hsv": list(self.hsv),
                "kind": self.kind, "score": round(self.score, 3), **self.extra}


def pins_interval_s(pins_s) -> float:
    """Seconds between two pin screenshots for a waze_pins_s / --waze-pins value: 0.0 (off) for 0, a negative
    value or one that is not a finite number (a NaN would run the loop with no pause), else the value kept within
    MIN_PINS_S..MAX_PINS_S. Twin of WazeVision.pinIntervalMs."""
    try:
        v = float(pins_s)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v) or v <= 0:
        return 0.0
    return min(max(v, MIN_PINS_S), MAX_PINS_S)


def fill_family(h: int, s: int, v: int) -> str:
    """OpenCV hue (0..179) to a colour family name."""
    if s < MIN_SAT:
        return "grey"
    if h < 8 or h >= 170:
        return "red"
    if h < 18:
        return "orange"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    if h < 150:
        return "purple"
    return "pink"


def find_pins(bgr: np.ndarray, top: int = 0, bottom: int | None = None,
              white: np.ndarray | None = None) -> list[Pin]:
    """Pins in a BGR image. ``top``/``bottom`` limit the search to the map band (rows); ``white`` is the rim
    mask (every channel at least WHITE_MIN when not given). Radii scale with the image's short side over 1080
    (its width in portrait, its height in landscape).

    A pin's disc is a 4-connected patch of non-white pixels walled in by white. For each such patch: the
    patch plus what it encloses (white parts of the icon) is the disc; the white pixels next to it are the
    inner edge of the rim; the circle is centred on the disc's centroid and reaches the farthest of those
    edge pixels. It is a pin when that circle's radius is in range, the disc fills the circle, a ring just
    outside it is mostly white, and the band just inside it is coloured."""
    if cv2 is None or bgr is None or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]
    top = max(int(top), 0)
    bottom = h if bottom is None else min(int(bottom), h)
    bh = bottom - top
    if bh < 3 or w < 3:
        return []
    band = np.ascontiguousarray(bgr[top:bottom])
    wb = (band.min(axis=2) >= WHITE_MIN) if white is None else np.asarray(white[top:bottom], bool)
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    scale = min(w, h) / 1080.0
    lo, hi = MIN_R * scale, MAX_R * scale
    n, labels, stats, _ = cv2.connectedComponentsWithStats((~wb).astype(np.uint8), connectivity=4)
    pins: list[Pin] = []
    for lab in range(1, n):
        x0, y0, cw, ch = (int(v) for v in stats[lab][:4])
        if x0 == 0 or y0 == 0 or x0 + cw == w or y0 + ch == bh:
            continue  # touches the band's edge: the map around the pins, or a pin cut off
        side = max(cw, ch)
        if side > 2 * hi or side < lo:
            continue
        pin = _candidate(labels[y0 - 1:y0 + ch + 1, x0 - 1:x0 + cw + 1] == lab, x0 - 1, y0 - 1,
                         wb, hsv, scale, lo, hi)
        if pin is not None:
            pin.y += top
            pins.append(pin)
    return _dedupe(pins)


def _candidate(comp: np.ndarray, ox: int, oy: int, wb: np.ndarray, hsv: np.ndarray, scale: float,
               lo: float, hi: float) -> Pin | None:
    """One patch (``comp``, a crop with a one-pixel margin whose corner is at ``ox``, ``oy``) tested as a pin."""
    # outside: what the crop's margin reaches without crossing the patch (8-connected, the twin of 4 for it)
    _, outl = cv2.connectedComponents((~comp).astype(np.uint8), connectivity=8)
    outside = outl == outl[0, 0]
    near = np.zeros_like(comp)
    near[1:, :] |= comp[:-1, :]
    near[:-1, :] |= comp[1:, :]
    near[:, 1:] |= comp[:, :-1]
    near[:, :-1] |= comp[:, 1:]
    fy, fx = np.nonzero(~outside)
    ey, ex = np.nonzero(near & outside)
    nf, ne = len(fx), len(ex)
    if nf == 0 or ne == 0:
        return None
    cx = (int(fx.sum()) + nf * ox) / nf
    cy = (int(fy.sum()) + nf * oy) / nf
    dx = (ex + ox) - cx
    dy = (ey + oy) - cy
    r2 = float((dx * dx + dy * dy).max())
    r = math.sqrt(r2)
    if not lo <= r <= hi:
        return None
    if (nf + ne / 2 - 1) / (math.pi * r2) < MIN_FILL:
        return None
    ix, iy = round(cx), round(cy)
    r_in, r_out = max(round(r - scale), 1), round(r + 3 * scale)
    r_a, r_b = max(round(r - 2 * scale), 1), max(round(r * 0.8), 1)
    r_c = max(round(r * 0.65), 1)
    bh, w = wb.shape
    y0, y1 = max(iy - r_out, 0), min(iy + r_out + 1, bh)
    x0, x1 = max(ix - r_out, 0), min(ix + r_out + 1, w)
    if y0 >= y1 or x0 >= x1:
        return None
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = (xx - ix) ** 2 + (yy - iy) ** 2
    white = wb[y0:y1, x0:x1]
    # the rim is a thin (about 3 px) pure-white band right at the edge of the disc
    ring = (d2 > r_in * r_in) & (d2 <= r_out * r_out)
    n_ring = int(ring.sum())
    if n_ring == 0 or int((ring & white).sum()) / n_ring < MIN_RIM:
        return None
    # the fill colour shows in a band just inside the rim; the icon sits in the middle
    win = hsv[y0:y1, x0:x1]
    px = win[(d2 > r_b * r_b) & (d2 <= r_a * r_a) & ~white]
    if len(px) < MIN_BAND_PX:
        return None
    hh, ss, vv = (int(np.median(px[:, k])) for k in range(3))
    # hue is circular: reds sit at both ends, so take the median of the shifted hue when it straddles 0
    hue = px[:, 0].astype(int)
    if 5 * int((hue < 10).sum()) > len(hue) and 5 * int((hue > 165).sum()) > len(hue):
        hh = int(np.median((hue + 90) % 180) - 90) % 180
    fam = fill_family(hh, ss, vv)
    if fam == "grey":
        return None
    pin = Pin(ix, iy, round(r), fam, (hh, ss, vv))
    _classify(pin, win[d2 <= r_c * r_c])
    return pin


def _classify(pin: Pin, centre: np.ndarray) -> None:
    """Category from the disc colour, and for a yellow disc whether the icon is the red vehicle.

    Only what was checked against real cards is named; the rest keeps ``kind`` None. The card the pin opens
    (waze_reader.takeover_card) is what names the alert exactly."""
    pin.kind = FILL_KIND.get(pin.fill)
    if len(centre) == 0:
        return
    red = ((centre[:, 0] < 8) | (centre[:, 0] >= 170)) & (centre[:, 1] >= 120) & (centre[:, 2] >= 120)
    share = int(red.sum()) / len(centre)
    pin.extra["icon_red"] = round(share, 3)
    if pin.fill == "yellow":
        pin.extra["icon"] = "vehicle" if share >= ICON_RED else "dark"
        pin.score = 1.0 if pin.extra["icon"] == "dark" else 0.5
    elif pin.kind:
        pin.score = 1.0


def _dedupe(pins: list[Pin]) -> list[Pin]:
    """The larger of two overlapping finds, then reading order."""
    out: list[Pin] = []
    for p in sorted(pins, key=lambda p: (-p.r, p.y, p.x)):
        if all((p.x - q.x) ** 2 + (p.y - q.y) ** 2 > (max(p.r, q.r)) ** 2 for q in out):
            out.append(p)
    return sorted(out, key=lambda p: (p.y, p.x))


def downscale(bgr: np.ndarray, factor: int = FACTOR) -> tuple[np.ndarray, np.ndarray]:
    """The image ``factor`` times smaller and its rim mask: a block's colour is its mean rounded half up (what
    cv2.INTER_AREA gives at exactly 2x), and a block is white when any of its pixels is."""
    h, w = bgr.shape[:2]
    hs, ws = h // factor, w // factor
    crop = bgr[:hs * factor, :ws * factor]
    if cv2 is not None and factor == 2 and hs > 0 and ws > 0:
        # the same numbers about 25 times faster (checked on 111 real screenshots): cv2's area resize at 2x is
        # (sum + 2) >> 2, and a 0/255 mask block with any 255 in it averages above 0
        crop = np.ascontiguousarray(crop)
        small = cv2.resize(crop, (ws, hs), interpolation=cv2.INTER_AREA)
        rim = cv2.inRange(crop, (WHITE_MIN,) * 3, (255,) * 3)
        return small, cv2.resize(rim, (ws, hs), interpolation=cv2.INTER_AREA) > 0
    white = (crop.min(axis=2) >= WHITE_MIN).reshape(hs, factor, ws, factor).any(axis=(1, 3))
    total = crop.reshape(hs, factor, ws, factor, 3).sum(axis=(1, 3), dtype=np.uint32)
    small = ((total + factor * factor // 2) // (factor * factor)).astype(np.uint8)
    return small, white


def screen_pins(bgr: np.ndarray, top: int | None = None, bottom: int | None = None,
                factor: int = FACTOR) -> list[Pin]:
    """Pins on a whole screenshot, in screen pixels. The search runs on a copy ``factor`` times smaller
    (``downscale``); ``top`` defaults to the status bar's height (TOP_FRAC), ``bottom`` to the screen's."""
    if bgr is None or bgr.size == 0 or factor < 1:
        return []
    h = bgr.shape[0]
    top = int(round(h * TOP_FRAC)) if top is None else int(top)
    bottom = h if bottom is None else int(bottom)
    small, white = downscale(bgr, factor)
    pins = find_pins(small, (top + factor - 1) // factor, bottom // factor, white=white)
    for p in pins:
        p.x = p.x * factor + factor // 2
        p.y = p.y * factor + factor // 2
        p.r = p.r * factor
    return pins

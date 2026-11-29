"""Pin finder tests; twin of WazeVisionTest.kt. The pins are drawn with plain integer maths (no cv2 drawing), the
same way in both, so both sides expect the same numbers."""
import numpy as np

from wazeomatic.waze_vision import downscale, fill_family, find_pins, pins_interval_s, screen_pins

WHITE = (255, 255, 255)
YELLOW = (0, 200, 255)   # BGR; hue 24, real Waze's is 23
ORANGE = (60, 120, 250)
MAP = (45, 40, 35)
DARK_ICON = (30, 40, 60)
RED_ICON = (40, 40, 230)
CLOSURE_ICON = (40, 30, 120)


def _canvas(w, h):
    return np.full((h, w, 3), MAP, np.uint8)


def _d2(im, x, y):
    yy, xx = np.ogrid[:im.shape[0], :im.shape[1]]
    return (xx - x) ** 2 + (yy - y) ** 2


def _disc(im, x, y, r, colour):
    im[_d2(im, x, y) <= r * r] = colour


def _ring(im, x, y, r, colour):
    """About three pixels wide."""
    d2 = _d2(im, x, y)
    im[(d2 > (r - 2) ** 2) & (d2 <= (r + 1) ** 2)] = colour


def _triangle(im, a, b, c, colour):
    yy, xx = np.ogrid[:im.shape[0], :im.shape[1]]

    def side(p, q):
        return (q[0] - p[0]) * (yy - p[1]) - (q[1] - p[1]) * (xx - p[0])
    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    im[((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))] = colour


def _rect(im, x0, y0, x1, y1, colour):
    im[y0:y1 + 1, x0:x1 + 1] = colour


def _pin(im, x, y, fill, r=45, icon=None):
    """A drawn stand-in for a Waze report pin: white rim, speech-bubble tail, coloured disc, optional icon."""
    _disc(im, x, y, r + 3, WHITE)
    _triangle(im, (x + r // 2, y + r - 5), (x + r, y + r + 15), (x + r - 5, y + r // 2), WHITE)
    _disc(im, x, y, r, fill)
    if icon is not None:
        _rect(im, x - r // 3, y - r // 4, x + r // 3, y + r // 4, icon)


def _map_with_pins():
    im = _canvas(1080, 2400)
    _pin(im, 300, 900, YELLOW, icon=DARK_ICON)            # dark icon, as the pothole pin
    _pin(im, 700, 900, YELLOW, icon=RED_ICON)             # red vehicle icon
    _pin(im, 500, 1400, ORANGE, icon=CLOSURE_ICON)        # closure
    _disc(im, 800, 1600, 40, (200, 120, 40))              # another driver's avatar: no white rim
    _ring(im, 200, 1700, 120, WHITE)                      # a big white ring: too large for a pin
    return im


def _got(pins):
    return [(p.x, p.y, p.r, p.fill, p.hsv, p.kind, p.icon) for p in pins]


def test_fill_family():
    assert fill_family(23, 255, 255) == "yellow"
    assert fill_family(9, 179, 253) == "orange"
    assert fill_family(0, 200, 200) == "red"
    assert fill_family(100, 40, 200) == "grey"


def test_report_pins_found_and_avatar_ignored():
    pins = find_pins(_map_with_pins(), top=540, bottom=1980)
    assert _got(pins) == [(300, 900, 46, "yellow", (24, 255, 255), "hazard", "dark"),
                          (700, 900, 46, "yellow", (24, 255, 255), "hazard", "vehicle"),
                          (500, 1400, 46, "orange", (9, 194, 250), "closure", None)]
    assert [p.extra["icon_red"] for p in pins] == [0.0, 0.253, 0.253]


def test_the_half_size_search_finds_the_same_pins():
    pins = screen_pins(_map_with_pins(), top=540, bottom=1980)
    assert _got(pins) == [(301, 901, 46, "yellow", (24, 255, 255), "hazard", "dark"),
                          (701, 901, 46, "yellow", (24, 255, 255), "hazard", "vehicle"),
                          (501, 1401, 46, "orange", (9, 194, 250), "closure", None)]


def test_pins_outside_the_map_band_are_skipped():
    im = _canvas(1080, 2400)
    _pin(im, 500, 300, YELLOW)
    assert find_pins(im, top=540, bottom=1980) == []
    assert len(find_pins(im)) == 1
    assert screen_pins(im, top=540) == []
    assert len(screen_pins(im)) == 1          # below the status bar


def test_scales_with_screen_width():
    im = np.full((1600, 720, 3), MAP, np.uint8)
    _pin(im, 360, 800, YELLOW, r=30)
    pins = find_pins(im)
    assert _got(pins) == [(360, 800, 31, "yellow", (24, 255, 255), "hazard", "dark")]
    assert _got(screen_pins(im)) == [(361, 801, 32, "yellow", (24, 255, 255), "hazard", "dark")]


def _landscape_map_with_pins():
    """The pins of _map_with_pins on a landscape screen (2400 x 1080), x and y swapped."""
    im = _canvas(2400, 1080)
    _pin(im, 900, 300, YELLOW, icon=DARK_ICON)
    _pin(im, 900, 700, YELLOW, icon=RED_ICON)
    _pin(im, 1400, 500, ORANGE, icon=CLOSURE_ICON)
    _disc(im, 1600, 800, 40, (200, 120, 40))
    _ring(im, 1900, 500, 120, WHITE)
    return im


def test_landscape_scales_with_the_short_side():
    # twin of landscapeScalesWithTheShortSide: Waze draws a pin at the same size in either orientation, so the
    # radius window follows the short side; scaled by the width (2400 / 1080) these pins were all missed
    im = _landscape_map_with_pins()
    pins = find_pins(im)
    assert _got(pins) == [(900, 300, 46, "yellow", (24, 255, 255), "hazard", "dark"),
                          (1400, 500, 46, "orange", (9, 194, 250), "closure", None),
                          (900, 700, 46, "yellow", (24, 255, 255), "hazard", "vehicle")]
    assert [p.extra["icon_red"] for p in pins] == [0.0, 0.253, 0.253]
    assert _got(screen_pins(im)) == [(901, 301, 46, "yellow", (24, 255, 255), "hazard", "dark"),
                                     (1401, 501, 46, "orange", (9, 194, 250), "closure", None),
                                     (901, 701, 46, "yellow", (24, 255, 255), "hazard", "vehicle")]


def test_pins_interval_is_off_for_zero_negative_or_not_a_number():
    # twin of pinIntervalIsOffForZeroNegativeOrNotANumber: a NaN would run the screenshot loop with no pause
    assert pins_interval_s(3) == 3.0
    assert pins_interval_s(0.2) == 1.0          # the platform refuses two screenshots closer than a second
    assert pins_interval_s(120) == 60.0
    for off in (0, -1, float("nan"), float("inf"), float("-inf"), None, "x"):
        assert pins_interval_s(off) == 0.0, off


def test_red_disc_hue_wraps_around_zero():
    im = _canvas(1080, 2400)
    _pin(im, 500, 1000, (0, 10, 255))                    # hue 1
    yy, xx = np.ogrid[:2400, :1080]
    stripes = ((xx - 500) ** 2 + (yy - 1000) ** 2 <= 45 * 45) & (xx % 2 == 0)
    im[stripes] = (12, 0, 255)                           # hue 178 on every other column
    assert _got(find_pins(im)) == [(500, 1000, 46, "red", (1, 255, 255), None, None)]
    assert _got(screen_pins(im)) == [(501, 1001, 46, "red", (0, 250, 255), None, None)]


def test_a_grey_disc_or_a_broken_rim_is_not_a_pin():
    im = _canvas(1080, 2400)
    _pin(im, 300, 900, (150, 150, 150))                  # grey marker with a white rim
    _disc(im, 700, 900, 48, WHITE)
    _rect(im, 640, 900, 760, 960, MAP)                   # rim gone on the lower half
    _disc(im, 700, 900, 45, YELLOW)
    _rect(im, 462, 1362, 538, 1438, WHITE)
    _rect(im, 465, 1365, 535, 1435, YELLOW)              # a square with a white edge: a sign, not a pin
    assert find_pins(im) == []
    assert screen_pins(im) == []


def test_downscale_rounds_half_up_and_keeps_thin_white():
    im = np.array([[[1, 2, 3], [2, 3, 4], [255, 255, 255], [0, 0, 0]],
                   [[3, 4, 5], [4, 5, 7], [0, 0, 0], [10, 20, 30]]], np.uint8)
    small, white = downscale(im)
    assert small.tolist() == [[[3, 4, 5], [66, 69, 71]]]
    assert white.tolist() == [[False, True]]


def test_downscale_gives_the_same_numbers_without_cv2(monkeypatch):
    import wazeomatic.waze_vision as wv
    rng = np.random.default_rng(1)
    im = rng.integers(0, 256, (241, 109, 3), dtype=np.uint8)
    im[::3, ::5] = 250                                   # lone near-white pixels
    fast = wv.downscale(im)
    monkeypatch.setattr(wv, "cv2", None)
    slow = wv.downscale(im)
    assert fast[0].shape == (120, 54, 3) and fast[1].any()
    assert np.array_equal(fast[0], slow[0]) and np.array_equal(fast[1], slow[1])


def test_the_adb_reader_searches_screenshots_of_real_waze_only():
    # the desktop side of WazeWatcherService's screenshot loop: real Waze only (not the mock), the PNG is decoded
    # in memory and dropped, and a pin goes to on_pin once, not again in the next screenshot
    import cv2

    from wazeomatic.waze_reader import AdbWazeReader, WazeAlerts
    png = cv2.imencode(".png", _map_with_pins())[1].tobytes()
    front = {"pkg": "com.wazeomatic.mockwaze"}
    calls = []

    def run(*args, timeout=10.0, binary=False):
        calls.append(args)
        if args[:2] == ("shell", "dumpsys"):
            return "  mCurrentFocus=Window{1 u0 " + front["pkg"] + "/a.MainActivity}"
        assert args == ("exec-out", "screencap", "-p") and binary
        return png

    got = []
    reader = AdbWazeReader(WazeAlerts(), pins_s=3.0, on_pin=lambda p, w, h: got.append((p.x, p.y, p.fill, w, h)))
    reader._run = run
    assert reader.pins_once() is None and len(calls) == 1
    front["pkg"] = "com.waze"
    assert _got(reader.pins_once()) == [(301, 901, 46, "yellow", (24, 255, 255), "hazard", "dark"),
                                        (701, 901, 46, "yellow", (24, 255, 255), "hazard", "vehicle"),
                                        (501, 1401, 46, "orange", (9, 194, 250), "closure", None)]
    assert got == [(301, 901, "yellow", 1080, 2400), (701, 901, "yellow", 1080, 2400),
                   (501, 1401, "orange", 1080, 2400)]
    assert len(reader.pins_once()) == 3 and len(got) == 3 and reader.shots == 2


def test_the_adb_reader_takes_no_screenshot_under_the_shade_or_with_the_screen_off():
    # a screenshot holds the whole screen: none while the notification shade or the lock screen has the focus
    # (the focused app is still Waze under it, which is all the alert read needs) or while the screen is off
    from wazeomatic.waze_reader import AdbWazeReader, WazeAlerts
    state = {"window": "  mCurrentFocus=Window{9a1b2c3 u0 NotificationShade}\n"
                       "  mFocusedApp=ActivityRecord{4d5e6f7 u0 com.waze/.FreeMapAppActivity t12}",
             "power": "  mWakefulness=Awake"}
    calls = []

    def run(*args, timeout=10.0, binary=False):
        calls.append(args)
        if args[:3] == ("shell", "dumpsys", "window"):
            return state["window"]
        if args[:3] == ("shell", "dumpsys", "power"):
            return state["power"]
        raise AssertionError(f"not expected: {args}")

    reader = AdbWazeReader(WazeAlerts(), pins_s=3.0)
    reader._run = run
    assert reader.foreground_package() == "com.waze" and reader.focused_package() == ""
    assert reader.pins_once() is None
    state["window"] = "  mCurrentFocus=Window{1 u0 com.waze/com.waze.FreeMapAppActivity}"
    for asleep in ("Asleep", "Dozing"):
        state["power"] = "  mWakefulness=" + asleep
        assert reader.screen_on() is False and reader.pins_once() is None
    assert reader.shots == 0 and not any(a[0] == "exec-out" for a in calls)

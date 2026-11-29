import numpy as np

from wazeomatic.hood import HoodEstimator


def _frames(n, h=180, w=320, dash_frac=0.0, still=False, seed=0):
    """Synthetic drive: scrolling texture (road) with an optional static band at the bottom."""
    rng = np.random.default_rng(seed)
    texture = rng.integers(0, 255, size=(h * 3, w), dtype=np.uint8)
    dash = rng.integers(60, 120, size=(h, w), dtype=np.uint8)
    cut = int(h * (1 - dash_frac))
    for i in range(n):
        off = 0 if still else (i * 7) % (h * 2)
        img = texture[off:off + h].copy()
        if dash_frac > 0:
            img[cut:] = dash[cut:]
        yield np.repeat(img[:, :, None], 3, axis=2)


def test_estimator_finds_a_static_dashboard_band():
    est = HoodEstimator(min_frac=0.10)
    for fr in _frames(60, dash_frac=0.25):
        frac = est.update(fr)
    assert 0.20 <= frac <= 0.30


def test_estimator_never_drops_below_minimum_or_above_maximum():
    est = HoodEstimator(min_frac=0.10, max_frac=0.40)
    for fr in _frames(60, dash_frac=0.0):
        frac = est.update(fr)
    assert frac == 0.10
    est2 = HoodEstimator(min_frac=0.10, max_frac=0.30)
    for fr in _frames(60, dash_frac=0.4):
        frac2 = est2.update(fr)
    assert frac2 == 0.30


def test_estimator_waits_for_min_frames_and_ignores_standstill():
    est = HoodEstimator(min_frac=0.10, min_frames=30)
    for i, fr in enumerate(_frames(20, dash_frac=0.25)):
        assert est.update(fr) == 0.10
    # a still car (no scene motion) must not grow the zone
    est3 = HoodEstimator(min_frac=0.10)
    for fr in _frames(60, dash_frac=0.25, still=True):
        frac = est3.update(fr)
    assert frac == 0.10


def synth(w, h):
    """A fixed frame from integers only; HoodEstimatorTest.synth builds the same pixels (RGB there)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    r = (x * 7 + y * 3 + ((x * 31 + y * 17) * (x + 7 * y)) % 61) % 256
    g = (x * x // 9 + y * 5 + ((x * 13 + y * 29) * (3 * x + y)) % 53) % 256
    b = (255 - (x + 2 * y) % 256 + (x * x + y * y) % 47) % 256
    return np.dstack([b, g, r]).astype(np.uint8)


def _variation(m):
    return float(np.abs(np.diff(m, axis=1)).sum() + np.abs(np.diff(m, axis=0)).sum())


# the same numbers are in HoodEstimatorTest.reductionMatchesHoodPy, which pins the phone's reduction to these
REDUCE_SAMPLES = [0, 159, 7280, 14240, 14399, 1234, 7777, 1603, 9750, 5313]
REDUCE_GOLDEN = {
    (1280, 720): (1835881.5312, 503317.2344, [56.54688, 118.40625, 143.23438, 97.14062, 129.20312, 133.67188,
                                              124.20312, 126.18750, 175.64062, 141.60938]),
    (640, 480): (1836066.9375, 500679.9844, [44.21875, 141.06250, 149.15625, 127.98438, 109.90625, 106.34375,
                                             147.39062, 67.90625, 95.01562, 110.70312]),
}


def test_reduction_matches_the_phone_golden_numbers():
    for (w, h), (total, variation, values) in REDUCE_GOLDEN.items():
        g = HoodEstimator()._reduce(synth(w, h)).astype(np.float64)
        assert g.shape == (90, 160)
        assert abs(g.sum() - total) < 1.0
        assert abs(_variation(g) - variation) < 1.0
        assert np.allclose(g.ravel()[REDUCE_SAMPLES], values, atol=1e-3)


def _hash32(a):
    return (a.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)


def drive_frame(i, w=640, h=360, road=24, pillar=False, stripes=0, still_sides=False, busy=0, dim=1):
    """Scrolling road (texture 0..255, or 0..15 with road=28), a smooth dashboard over the bottom quarter and +-24
    sensor noise, from integer hashes only; optionally faint still stripes over the near road just above the dash (a
    reflection in the glass) or a still mount texture in the outermost 40 px column from 200 px down (the A-pillar
    and the phone mount). With still_sides the side blocks of the middle third (rows 120-240 px, x 40-200 and 440-600 px)
    stand still, with busy the middle third has a texture of 0..255 >> busy, and dim divides every pixel (dusk).
    HoodEstimatorTest.driveFrame builds the same pixels."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    off = (i * 7) % (h * 2)
    mid = (y >= 120) & (y < 240)
    if still_sides:
        off = np.where(mid & (((x >= 40) & (x < 200)) | ((x >= 440) & (x < 600))), 0, off)
    shift = np.where(mid, busy, road) if busy else road
    tex = (_hash32((x // 4) * 7919 + ((y + off) // 4) * 104729) >> np.asarray(shift, dtype=np.uint64)).astype(np.int64)
    dash = 60 + (_hash32((x // 4) * 31 + (y // 4) * 1009 + 5) >> np.uint64(24)).astype(np.int64) % 12
    g = np.where(y >= 270, dash, tex)
    if stripes:
        g = np.where((y >= 170) & (y < 270) & ((x // 8) % 2 == 0), g + stripes, g)
    if pillar:
        mount = (_hash32((x // 4) * 131 + (y // 4) * 7 + 11) >> np.uint64(24)).astype(np.int64)
        g = np.where((x < 40) & (y >= 200), mount, g)
    noise = (_hash32(x * 73 + y * 151 + i * 997 + 1) >> np.uint64(16)).astype(np.int64) % 49 - 24
    g = (np.clip(g + noise, 0, 255) // dim).astype(np.uint8)
    return np.dstack([g, g, g])


def _drive(est, **kw):
    for i in range(60):
        frac = est.update(drive_frame(i, **kw))
    return frac


# hood.py's band ratios on the drive, also in HoodEstimatorTest.noisyDashboardGrowsTheZoneAsOnTheDesktop
DRIVE_RATIOS = [0.0783, 0.0769, 0.0793, 0.0771, 0.0788, 0.0778, 0.0778, 0.0789, 0.0775, 0.0787, 0.0779, 0.0779,
                0.0791, 0.3556, 0.8168, 0.8089, 0.8076, 0.8109]


def test_noisy_dashboard_grows_the_zone():
    est = HoodEstimator()
    for i in range(60):
        frac = est.update(drive_frame(i))
    assert abs(frac - 4 / 18) < 1e-6
    assert np.allclose(est.ratios(), DRIVE_RATIOS, atol=1e-3)


def test_a_bilinear_shrink_keeps_the_noise_and_the_minimum_zone():
    # why the reduction must be an area average on both sides: sampled bilinearly (the phone's old bitmap
    # shrink, approximated here by INTER_LINEAR) the same frames keep their noise and the zone never grows
    import cv2

    class Bilinear(HoodEstimator):
        def _reduce(self, frame_bgr):
            g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            return cv2.resize(g, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    est = Bilinear()
    for i in range(60):
        frac = est.update(drive_frame(i))
    assert frac == 0.10


# the side rule (sides=True) on the drive over a smooth road: ratios over the side blocks, floored; also in
# HoodEstimatorTest.sideRuleFindsTheDashboardAndItsRim
SIDE_RATIOS = [0.0703, 0.0676, 0.0714, 0.0683, 0.0680, 0.0707, 0.0675, 0.0706, 0.0691, 0.0686, 0.0697, 0.0708,
               0.0703, 0.8627, 0.6249, 0.6306, 0.6215, 0.6015]


def test_side_rule_finds_the_dashboard_and_its_rim():
    # the dash covers bands 14-17 and half of band 13 (its rim): five still bands plus half a band of margin
    est = HoodEstimator(sides=True)
    assert abs(_drive(est, road=28) - 5.5 / 18) < 1e-6
    assert np.allclose(est.ratios(), SIDE_RATIOS, atol=1e-3)


def test_side_rule_leaves_a_still_pillar_at_the_edge_out():
    # the mount in the outermost 40 px stands as still as the dash from 200 px down: read over the whole width it
    # takes the line to the 40 % maximum, the side rule does not read the outermost block
    assert _drive(HoodEstimator(), road=28, pillar=True) == 0.40
    assert abs(_drive(HoodEstimator(sides=True), road=28, pillar=True) - 5.5 / 18) < 1e-6


def test_side_rule_floor_keeps_faint_still_stripes_out():
    # a reflection in the glass 4 grey levels deep over the near road: the floor keeps it out, without the floor
    # it takes the line to the maximum
    assert abs(_drive(HoodEstimator(sides=True), road=28, stripes=4) - 5.5 / 18) < 1e-6
    assert _drive(HoodEstimator(sides=True, floor=0.0), road=28, stripes=4) == 0.40


def test_side_rule_takes_a_dashboard_much_smoother_than_the_scene_for_road():
    # the price of the floor: beside a busy road (texture 0..255) the same dash has under a tenth of the scene's
    # edges and the line stays at the minimum, where the whole-width rule finds four bands
    assert _drive(HoodEstimator(sides=True)) == 0.10


def test_side_rule_ignores_a_standing_car():
    # the hold of the default rule, on the side rule too: standing still, nothing in the picture moves, every band
    # looks like car and without the hold the zone would go to the 40 % maximum at every red light
    est = HoodEstimator(sides=True)
    for fr in _frames(60, dash_frac=0.25, still=True):
        frac = est.update(fr)
    assert frac == 0.10


def test_side_rule_learns_nothing_in_the_dark():
    # the same drive at a sixteenth of the light: too little edge energy to judge, the zone stays at the minimum
    est = HoodEstimator(sides=True)
    for i in range(60):
        frac = est.update(drive_frame(i, road=28, dim=16))
    assert frac == 0.10


def test_side_rule_takes_standstill_from_the_whole_width():
    # still side blocks over the middle third while the middle of the picture streams past: the whole width says
    # we are moving and the line is read; judged on the side blocks alone it would be held at the minimum
    est = HoodEstimator(sides=True)
    assert abs(_drive(est, road=28, still_sides=True) - 5.5 / 18) < 1e-6


def test_side_rule_takes_the_floor_from_the_middle_third():
    # a busier road ahead (texture 0..63 over the middle third) lifts the floor above the smooth dash, which then
    # counts as road; a floor from the whole frame, two thirds of it smooth, would find the dash
    assert _drive(HoodEstimator(sides=True), road=28, busy=26) == 0.10


def test_side_rule_rides_out_a_burst_of_still_stripes():
    # ten frames of strong still stripes over the near road after 150 frames of driving: the upper quartile of the
    # last 300 counts keeps the line on the dash, the highest count would hold the 40 % maximum for 30 s
    est = HoodEstimator(sides=True)
    trace = [est.update(drive_frame(i, road=28, stripes=40 if 150 <= i < 160 else 0)) for i in range(260)]
    assert max(trace) < 5.5 / 18 + 1e-6
    assert abs(trace[-1] - 5.5 / 18) < 1e-6

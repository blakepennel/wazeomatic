import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "mine_hidden_police", Path(__file__).resolve().parents[1] / "tools" / "mine_hidden_police.py")
mh = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mh  # dataclasses resolve string annotations through sys.modules
_spec.loader.exec_module(mh)


# ------------------------------------------------------------------ geometry and hints
def test_iou_and_inside_fraction():
    a = (0.5, 0.5, 0.2, 0.2)
    assert abs(mh.iou(a, a) - 1.0) < 1e-9
    assert mh.iou(a, (0.9, 0.9, 0.1, 0.1)) == 0.0
    half = (0.55, 0.5, 0.1, 0.2)                     # the right half of a
    assert abs(mh.iou(a, half) - 0.5) < 1e-9
    assert abs(mh.inside_frac(half, a) - 1.0) < 1e-9
    assert abs(mh.inside_frac(a, half) - 0.5) < 1e-9
    assert mh.grow(a, 0.25)[2] == a[2] * 1.5


def test_covered_fraction_counts_the_union_once():
    box = (0.5, 0.5, 0.2, 0.2)
    left = (0.45, 0.5, 0.1, 0.4)                     # covers the left half of the box
    assert abs(mh.covered_fraction(box, [left]) - 0.5) < 0.03
    assert abs(mh.covered_fraction(box, [left, left]) - 0.5) < 0.03
    assert mh.covered_fraction(box, []) == 0.0
    assert mh.covered_fraction(box, [(0.5, 0.5, 1.0, 1.0)]) == 1.0


def test_cover_front_only_counts_nearer_boxes():
    car = (0.5, 0.5, 0.2, 0.1)                       # bottom edge at 0.55
    nearer = (0.45, 0.55, 0.1, 0.2)                  # bottom at 0.65: in front, covers the left half
    farther = (0.45, 0.45, 0.1, 0.1)                 # bottom at 0.50: behind
    assert mh.in_front(car, nearer) and not mh.in_front(car, farther)
    assert abs(mh.cover_front(car, [nearer]) - 0.5) < 0.03
    assert mh.cover_front(car, [farther]) == 0.0
    copy = (0.5, 0.52, 0.2, 0.1)                     # the same car boxed twice (car and truck) is not cover
    assert mh.cover_front(car, [copy]) == 0.0


def test_edge_cut_sides():
    assert mh.edge_cut((0.5, 0.5, 0.2, 0.2)) == ""
    assert mh.edge_cut((0.05, 0.5, 0.1, 0.2)) == "L"
    assert mh.edge_cut((0.95, 0.95, 0.1, 0.1)) == "RB"
    assert mh.edge_cut((0.5, 0.5, 1.0, 1.0)) == "LRTB"


def test_dedupe_drops_the_weaker_copy():
    boxes = [(0.5, 0.5, 0.2, 0.2), (0.5, 0.51, 0.2, 0.2), (0.2, 0.2, 0.1, 0.1)]
    assert mh.dedupe(boxes, [0.6, 0.8, 0.5]) == [1, 2]


def test_app_candidates_follow_the_app_rule():
    w, h = 1000, 1000
    dets = [
        ["car", 0.90, 0.5, 0.5, 0.10, 0.10],   # 100 px: kept
        ["car", 0.30, 0.2, 0.5, 0.30, 0.30],   # largest, but under the app's 0.35
        ["truck", 0.50, 0.8, 0.5, 0.02, 0.10],  # 20 px wide: too small to classify
        ["person", 0.95, 0.5, 0.8, 0.05, 0.20],  # not a vehicle
        ["bus", 0.40, 0.3, 0.3, 0.20, 0.20],
        ["car", 0.60, 0.7, 0.7, 0.05, 0.05],
        ["car", 0.70, 0.1, 0.1, 0.06, 0.06],
        ["car", 0.80, 0.9, 0.1, 0.04, 0.04],
    ]
    # the four largest of the classifiable ones, largest first
    assert mh.app_candidates(dets, w, h) == [4, 0, 6, 5]
    # the per-class cap applies before the size order: only the two best cars survive
    assert mh.app_candidates(dets, w, h, max_per_class=2) == [4, 0, 7]


# ------------------------------------------------------------------ tracks
def _moving(n, x0=0.2, dx=0.02, y=0.5, w=0.1, h=0.08):
    return [(x0 + i * dx, y, w, h) for i in range(n)]


def test_link_tracks_follows_two_cars_and_bridges_a_gap():
    a, b = _moving(6), _moving(6, x0=0.7, dx=-0.01)
    frames = [[a[i], b[i]] for i in range(6)]
    frames[2] = [b[2]]                                # car a missed in one frame
    tracks = mh.link_tracks(frames, max_gap=2)
    assert len(tracks) == 2
    lens = sorted(len(t) for t in tracks)
    assert lens == [5, 6]


def test_link_tracks_area_guard_splits_a_sudden_jump():
    frames = [[(0.5, 0.5, 0.2, 0.2)], [(0.5, 0.5, 0.2, 0.2)], [(0.5, 0.5, 0.05, 0.05)]]
    assert len(mh.link_tracks(frames, min_iou=0.01, max_area_ratio=2.0)) == 2
    assert len(mh.link_tracks(frames, min_iou=0.01, max_area_ratio=100.0)) == 1


def test_extend_track_finds_the_hidden_part_and_skips_other_cars():
    car = (0.5, 0.5, 0.2, 0.1)
    hidden = (0.55, 0.5, 0.1, 0.1)                   # the right half: the car behind something
    other = (0.45, 0.5, 0.2, 0.1)                    # a different car that is in view with the police car
    frames = [
        {(0, 0): car},
        {(1, 0): hidden},
        {(2, 0): car, (2, 1): (0.9, 0.9, 0.05, 0.05)},
        {(3, 0): other},
        {(4, 0): hidden},
    ]
    track = {0: car, 2: car}
    fragment = {(1, 0): {1}, (2, 1): {2}, (3, 0): {2, 3}, (4, 0): {4}}
    ext = mh.extend_track(track, frames, fragment, window=3)
    assert ext[1] == (1, 0)                          # the gap
    assert 3 not in ext                              # its fragment shares frame 2 with the track
    assert ext[4] == (4, 0)                          # one miss, then found again
    assert mh.extend_track(track, frames, fragment, window=3, max_miss=1).get(4) is None


def test_extend_track_rejects_a_much_larger_box():
    car = (0.5, 0.5, 0.1, 0.1)
    frames = [{(0, 0): car}, {(1, 0): (0.5, 0.5, 0.3, 0.3)}]
    assert mh.extend_track({0: car}, frames, {}, window=2) == {}


def _items(ts, scores, roles=None, hinted=None):
    roles = roles or ["core"] * len(ts)
    hinted = hinted or [False] * len(ts)
    return [{"t": t, "score": s, "role": r, "hinted": hd} for t, s, r, hd in zip(ts, scores, roles, hinted)]


def test_pick_frames_best_first_spaced_and_capped():
    items = _items([0.0, 0.1, 0.2, 1.0, 2.0, 3.0, 4.0], [0.2, 0.9, 0.3, 0.4, 0.5, 0.6, 0.1])
    picks = mh.pick_frames(items, k=4, min_dt=0.5, quotas=())
    assert picks[0]["t"] == 0.1 and picks[0]["pick"] == "best"
    assert len(picks) == 4
    ts = sorted(p["t"] for p in picks)
    assert all(b - a >= 0.5 for a, b in zip(ts, ts[1:]))
    assert picks[1]["t"] == 4.0                      # the farthest from the best one next


def test_pick_frames_fills_the_quotas_first():
    ts = [i * 1.0 for i in range(10)]
    roles = ["core"] * 7 + ["extension"] * 3
    hinted = [False] * 10
    hinted[3] = True
    items = _items(ts, [0.9] * 10, roles, hinted)
    picks = mh.pick_frames(items, k=4, min_dt=0.5, quotas=(("extension", 2), ("hinted", 1)))
    why = [p["pick"] for p in picks]
    assert why == ["best", "extension", "extension", "hinted"]
    assert mh.pick_frames([], k=4) == []


# ------------------------------------------------------------------ photos
def test_water_fill_moves_a_thin_bins_share():
    assert mh.water_fill([10, 10, 10, 10], 8) == [2, 2, 2, 2]
    assert mh.water_fill([0, 1, 10, 10], 9) == [0, 1, 4, 4]
    assert sum(mh.water_fill([3, 3], 10)) == 6
    assert mh.water_fill([5], 0) == [0]


def test_score_bin_edges():
    assert mh.score_bin(0.0) == 0
    assert mh.score_bin(0.1) == 1
    assert mh.score_bin(0.85) == 3
    assert mh.score_bin(1.0) == 3


def test_pick_photo_boxes_share_cap_and_bins():
    cands = []
    for i in range(40):
        for k in range(3):                           # three boxes per photo
            cands.append({"group": f"p{i}", "score": (i % 10) / 10 + 0.05, "hinted": k < 2,
                          "used": i % 2 == 0, "order": i * 3 + k})
    picks = mh.pick_photo_boxes(cands, 20, hinted_share=0.75, per_photo=2)
    assert len(picks) == 20
    assert sum(p["hinted"] for p in picks) == 15
    assert max(Counter(p["group"] for p in picks).values()) <= 2
    assert len({mh.score_bin(p["score"]) for p in picks}) == 4


def test_pick_photo_boxes_takes_photos_v8_did_not_use_first():
    cands = [{"group": f"p{i}", "score": 0.6, "hinted": True, "used": i < 10, "order": i} for i in range(20)]
    picks = mh.pick_photo_boxes(cands, 5)
    assert len(picks) == 5 and not any(p["used"] for p in picks)


def test_pick_photo_boxes_with_few_candidates_takes_them_all():
    cands = [{"group": "a", "score": 0.9, "hinted": True, "used": False, "order": 1},
             {"group": "b", "score": 0.1, "hinted": False, "used": True, "order": 2}]
    assert len(mh.pick_photo_boxes(cands, 10)) == 2


# ------------------------------------------------------------------ shards and sheets
def test_assign_shards_keeps_groups_whole_and_balanced():
    groups = {f"g{i}": Counter({"photo": 1 + i % 3}) for i in range(30)}
    groups["big"] = Counter({"video": 20, "photo": 2})
    groups.update({f"v{i}": Counter({"video": 5}) for i in range(8)})
    shard = mh.assign_shards(groups, 3)
    assert set(shard) == set(groups)
    load = Counter()
    for g, s in shard.items():
        load[s] += sum(groups[g].values())
    assert max(load.values()) - min(load.values()) <= 6


def test_sheet_layout_four_by_four():
    lay = mh.sheet_layout(18)
    assert lay[0] == (1, 1, 1, 1)
    assert lay[5] == (1, 6, 2, 2)
    assert lay[15] == (1, 16, 4, 4)
    assert lay[16] == (2, 1, 1, 1)


def test_tile_and_sheet_rendering():
    img = np.zeros((300, 400, 3), np.uint8)
    img[100:200, 150:250] = 200
    box = (200 / 400, 150 / 300, 100 / 400, 100 / 300)
    x1, y1, side = mh.context_box(box, 400, 300, ctx=0.3)
    assert side == 160 and (x1, y1) == (120, 70)
    tile = mh.render_tile(img, box, "17")
    assert tile.shape == (224, 224, 3)
    assert tile[5:15, 3:15].max() == 255             # the label, white on black, top left
    edge = mh.render_tile(img, (0.02, 0.5, 0.04, 0.2), "3")   # past the frame edge: grey padding
    assert (edge[112, 60] == 114).all()
    sheet = mh.render_sheet([tile] * 5, "shard1 sheet 001")
    assert sheet.shape == (26 + 4 * 224 + 5 * 4, 4 * 224 + 5 * 4, 3)


# ------------------------------------------------------------------ v8's crops and source metadata
def test_v8_index_reads_the_crop_names():
    v8 = mh.V8Index()
    v8.add("train", "police", "cm_NYPD_car")
    v8.add("train", "police", "cm_NYPD_car_d0")
    v8.add("val", "ambulance", "cm_Some_ambulance")
    v8.add("train", "police", "mt_074d2237_t0_f012_d1")
    v8.add("val", "police", "mn_av_8aaa2fac_f15_0")
    v8.add("train", "civilian", "mt_abcdef01_t3_f007")
    v8.add("train", "police", "mn_bdd_014ed2a6-663177f6_0_d2")
    v8.add("val", "civilian", "bdd_0d921414-1f2de3de_3")
    assert v8.photo_splits("police", "NYPD_car") == {"train"}
    assert v8.photo_splits("police", "Some_ambulance") == set()
    assert v8.photo_splits("ambulance", "Some_ambulance") == {"val"}
    assert v8.frame[("074d2237", 12)] == {"train"}
    assert v8.clip_splits("8aaa2fac") == {"val"}
    assert v8.police_clips() == ["074d2237", "8aaa2fac"]
    assert v8.bdd["014ed2a6-663177f6"] == {"train"}
    assert v8.bdd["0d921414-1f2de3de"] == {"val"}
    assert mh.splits_str({"val", "train"}) == "train+val" and mh.splits_str(set()) == "none"


def test_v8_index_cuts_long_photo_names_like_the_builder():
    v8 = mh.V8Index()
    long = "x" * 90
    v8.add("train", "police", "cm_" + long[:80])
    assert v8.photo_splits("police", long) == {"train"}


def test_clean_author_drops_contact_details():
    assert mh.clean_author("Road Shooter") == "Road Shooter"
    assert mh.clean_author("Some User (Some User)\nI'd appreciate if you could mail me (someone@example.org)") \
        == "Some User (Some User)"
    text = "This video was created by A. Person. Contact information - e-mail: someone@example.org. Other videos"
    out = mh.clean_author(text)
    assert "@" not in out and "e-mail" not in out and out.startswith("This video was created by A. Person")
    assert mh.clean_author("someone@example.org" + chr(0xFFFD)) == "unknown"
    assert "@" not in mh.clean_author("Name <a href='x'>someone@example.org</a>")
    assert "example" not in mh.clean_author("Name, someone (at) example (dot) org")
    assert mh.clean_author("") == "unknown"


def test_author_key_and_slug():
    assert mh.author_key("Road-Shooter", "a.jpg") == "commons:roadshooter"
    assert mh.author_key("unknown", "a.jpg") == "file:a.jpg"
    title = "videos_of_police/Vid" + chr(0xE9) + "o Police (Paris) 2013"
    assert mh.slug(title) == "videos_of_police_Vid_o_Police_Paris_2013"
    assert mh.slug("???") == "x"
    assert len(mh.slug("a" * 100, 40)) == 40


def test_roadwork_keys_group_videos_and_photo_runs():
    names = ["washington_dc_fae48e021900459db8f3f73531f16ed0_000003_02670.jpg",
             "washington_dc_fae48e021900459db8f3f73531f16ed0_000002_13320.jpg",
             "new_york_city_0123456789abcdef0123456789abcdef_000001_00030.jpg",
             "IMG_4297.JPG", "IMG_4298.JPG", "IMG_4053.JPG", "odd.jpg"]
    keys = mh.roadwork_keys(names)
    assert keys[names[0]] == keys[names[1]] == "rw:washington_dc_fae48e02"
    assert keys[names[2]] == "rw:new_york_city_01234567"
    assert keys["IMG_4297.JPG"] == keys["IMG_4298.JPG"] != keys["IMG_4053.JPG"]
    assert keys["odd.jpg"] == "rw:odd"
    assert mh.group_runs([1, 2, 10, 12, 20]) == {1: 1, 2: 1, 10: 10, 12: 10, 20: 20}


def test_parse_truth_file(tmp_path):
    p = tmp_path / "truth.txt"
    p.write_text("# header\n11ba4e81  # Miami sedan, parked\n\n# 7f7e4709 maybe\nf3cd0d0d\n", encoding="utf-8")
    assert mh.parse_truth_file(p) == {"11ba4e81": "Miami sedan, parked", "f3cd0d0d": ""}


def test_match_truth_prefers_overlap_and_accepts_a_visible_part():
    tbox = (0.5, 0.5, 0.2, 0.2)
    rec = {"veh": [["car", 0.9, 0.8, 0.8, 0.1, 0.1, [0, 1, 0, 0]],
                   ["car", 0.6, 0.45, 0.5, 0.1, 0.2, [0, 0, 0, 1]]]}   # the left half of the truth box
    j, o = mh.match_truth(rec, tbox)
    assert j == 1 and abs(o - 0.5) < 1e-6
    assert mh.match_truth({"veh": [rec["veh"][0]]}, tbox) == (None, 0.0)


LABELS = ["ambulance", "civilian", "fire", "police"]


def _group(kind="roadwork"):
    return {"kind": kind, "group": "img1", "shard_key": "rw:img1", "rel": "roadwork/images/img1.jpg", "src": "x",
            "title": "", "page": "", "licence": "ODC-By 1.0", "author": "", "truth": "annotated", "truth_note": ""}


def test_truth_items_give_one_crop_per_car():
    rec = {"f": 0, "t": 0.0, "w": 1000, "h": 1000, "oth": [],
           "veh": [["car", 0.9, 0.30, 0.5, 0.20, 0.20, [0.0, 0.1, 0.0, 0.9]],
                   ["car", 0.8, 0.70, 0.5, 0.30, 0.20, [0.0, 0.8, 0.0, 0.2]]],
           "truth": [[0.30, 0.5, 0.20, 0.20, 1, [0.0, 0.0, 0.0, 1.0]],        # car A: detector box 0
                     [0.301, 0.5, 0.20, 0.20, 1, [0.0, 0.0, 0.0, 1.0]],       # car A annotated twice
                     [0.66, 0.5, 0.20, 0.20, 0, [0.0, 0.0, 0.0, 1.0]],        # car B: box 1 fits it best
                     [0.76, 0.5, 0.20, 0.20, 0, [0.0, 0.5, 0.0, 0.5]],        # car C behind B: box 1 is taken
                     [0.10, 0.1, 0.05, 0.05, 0, [0.2, 0.2, 0.2, 0.4]]]}       # nothing detected there
    items = mh.truth_items(_group(), rec, LABELS)
    assert [it["box_source"] for it in items] == ["coco", "coco", "truth", "truth"]
    assert items[0]["box"] == (0.30, 0.5, 0.20, 0.20) and items[0]["truth_occluded"] == 1
    assert items[1]["box"] == (0.70, 0.5, 0.30, 0.20) and abs(items[1]["truth_iou"] - 0.667) < 1e-3
    assert items[2]["box"] == (0.76, 0.5, 0.20, 0.20) and items[2]["score"] == 0.5
    assert all(it["track_role"] == "annotated" for it in items)


def test_merge_frames_joins_the_annotations_of_one_image():
    def rec(box):
        return {"f": 0, "veh": [], "truth": [box + [0, []]]}

    first = rec([0.5, 0.5, 0.1, 0.1])
    pairs = [({"rel": "bdd/a.jpg", "group": "bdd_a_1"}, first),
             ({"rel": "bdd/a.jpg", "group": "bdd_a_7"}, rec([0.5, 0.5, 0.1, 0.1])),
             ({"rel": "bdd/b.jpg", "group": "bdd_b_0"}, rec([0.2, 0.2, 0.1, 0.1]))]
    out = mh.merge_frames(pairs)
    assert [g["group"] for g, _ in out] == ["bdd_a_1", "bdd_b_0"]
    assert [len(r["truth"]) for _, r in out] == [2, 1]
    assert len(first["truth"]) == 1                  # the scan records are left as they were


def test_index_row_pixels_and_probabilities():
    it = {"box": (0.5, 0.5, 0.2, 0.4), "img_w": 1000, "img_h": 500, "p": {"police": 0.25, "civilian": 0.75},
          "crop_id": 7, "kind": "commons_photo"}
    row = mh.index_row(it)
    assert (row["x1"], row["y1"], row["x2"], row["y2"]) == (400, 150, 600, 350)
    assert row["p_police"] == "0.2500" and row["p_fire"] == "0.0000"
    assert row["crop_id"] == 7 and row["group"] == ""
    assert list(row) == mh.INDEX_COLS

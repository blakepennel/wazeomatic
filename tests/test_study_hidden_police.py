import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "study_hidden_police", Path(__file__).resolve().parents[1] / "tools" / "study_hidden_police.py")
sh = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sh
_spec.loader.exec_module(sh)


def _write_labels(path: Path, rows) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["crop", "label", "borderline", "note"])
        w.writerows(rows)
    return path


# ------------------------------------------------------------------ labels and split
def test_read_labels_parses_and_refuses_bad_rows(tmp_path):
    p = _write_labels(tmp_path / "a.csv", [[1, "visible", "0", ""], [2, "partly_hidden", "1", "half behind a van"],
                                          [3, "not_police", "", "white taxi"]])
    out = sh.read_labels([p])
    assert out[1] == {"label": "visible", "borderline": 0, "note": ""}
    assert out[2]["borderline"] == 1 and out[2]["note"] == "half behind a van"
    assert out[3]["borderline"] == 0                  # an empty flag is 0
    with pytest.raises(ValueError):
        sh.read_labels([_write_labels(tmp_path / "b.csv", [[4, "hidden", "0", ""]])])
    with pytest.raises(ValueError):
        sh.read_labels([p, _write_labels(tmp_path / "c.csv", [[1, "visible", "0", ""]])])
    with pytest.raises(ValueError):
        sh.read_labels([_write_labels(tmp_path / "d.csv", [[5, "visible", "2", ""]])])


def test_unit_hash_is_fixed_and_salted():
    a = sh.unit_hash("av:11ba4e81", "split0")
    assert a == sh.unit_hash("av:11ba4e81", "split0")
    assert 0.0 <= a < 1.0
    assert a != sh.unit_hash("av:11ba4e81", "split1")


def _row(cid, key, label="visible", kind="commons_photo", v8="none"):
    return {"crop_id": cid, "shard_key": key, "label": label, "kind": kind, "v8_split": v8}


def test_assign_splits_rules():
    rows = [_row(1, "seen", v8="train"), _row(2, "seen"),                       # v8 saw the source: train
            _row(3, "argo", kind="argo_heldout"),                                # the clip logs: test
            _row(4, "seen", label="unusable")]                                   # unusable: skipped
    rows += [_row(10 + i, f"g{i}") for i in range(40)]                           # small groups: by hash
    rows += [_row(100 + i, "big", label="partly_hidden") for i in range(5)]      # all the hidden crops: train
    sp = sh.assign_splits(rows, test_share=0.5, seed=0, max_group_share=0.2, folds=5)
    assert sp[1]["split"] == sp[2]["split"] == "train" and sp[1]["why"] == "v8 saw the source"
    assert sp[3] == {"split": "test", "fold": -1, "why": "clip evaluation logs"}
    assert sp[4] == {"split": "skip", "fold": -1, "why": "unusable"}
    assert all(sp[100 + i]["why"] == "large group" and sp[100 + i]["split"] == "train" for i in range(5))
    hashed = [sp[10 + i] for i in range(40)]
    assert {s["why"] for s in hashed} == {"hash"}
    assert 8 <= sum(s["split"] == "test" for s in hashed) <= 32
    for s in sp.values():                                                        # folds only on train
        assert (0 <= s["fold"] < 5) if s["split"] == "train" else s["fold"] == -1
    # one group never straddles the split, and the same seed gives the same split
    assert sp[1]["fold"] == sp[2]["fold"]
    assert sp == sh.assign_splits(rows, test_share=0.5, seed=0, max_group_share=0.2, folds=5)


def test_read_split_round_trip(tmp_path):
    p = tmp_path / "split.csv"
    p.write_text("crop_id,split,fold,why,kind,shard_key,label,borderline\n"
                 "7,train,3,hash,roadwork,rw:x,visible,0\n8,test,-1,hash,roadwork,rw:y,not_police,1\n",
                 encoding="utf-8")
    assert sh.read_split(p) == {7: {"split": "train", "fold": 3, "why": "hash"},
                                8: {"split": "test", "fold": -1, "why": "hash"}}


# ------------------------------------------------------------------ training classes
def test_negative_class_reads_the_boxed_vehicle():
    assert sh.negative_class("white sedan") == "civilian"
    assert sh.negative_class("yellow taxi; ambulance behind") == "civilian"
    assert sh.negative_class("ambulance, lights off") == "ambulance"
    assert sh.negative_class("fire engine at a crossing") == "fire"
    assert sh.negative_class("small white pickup parked by an ambulance") is None
    assert sh.negative_class("") == "civilian"


def test_train_class():
    assert sh.train_class({"label": "visible"}) == "police"
    assert sh.train_class({"label": "partly_hidden", "borderline": 1}) == "police"
    assert sh.train_class({"label": "not_police", "borderline": 0, "note": "taxi"}) == "civilian"
    assert sh.train_class({"label": "not_police", "borderline": 1, "note": "taxi"}) is None
    assert sh.train_class({"label": "unusable"}) is None


# ------------------------------------------------------------------ police recall tables
def test_recall_rows_and_score_table():
    rows = [{"crop_id": 1, "label": "visible", "borderline": 0, "app_candidate": "1"},
            {"crop_id": 2, "label": "visible", "borderline": 1, "app_candidate": "0"},
            {"crop_id": 3, "label": "partly_hidden", "borderline": 0, "app_candidate": "1"},
            {"crop_id": 4, "label": "not_police", "borderline": 0, "app_candidate": "1"}]
    p = {1: 0.9, 2: 0.85, 3: 0.2, 4: 0.95}
    r = sh.recall_rows(rows, p, 0.85)
    assert r["visible"] == {"n": 2, "at_floor": 2, "share": 1.0}
    assert r["partly_hidden"] == {"n": 1, "at_floor": 0, "share": 0.0}
    assert r["not_police"]["at_floor"] == 1
    sp = {1: {"split": "test"}, 2: {"split": "test"}, 3: {"split": "train"}, 4: {"split": "test"}}
    t = sh.score_table(rows, sp, p, 0.85)
    assert t["test"]["all"]["visible"]["n"] == 2
    assert t["test"]["not_borderline"]["visible"]["n"] == 1
    assert t["test"]["app_candidates"]["visible"]["n"] == 1
    assert t["train"]["all"]["partly_hidden"]["n"] == 1 and t["train"]["all"]["visible"]["share"] is None


# ------------------------------------------------------------------ frame geometry
def test_frame_boxes_keep_the_app_threshold():
    rec = {"veh": [["car", 0.9, 0.5, 0.5, 0.2, 0.2, [0, 1, 0, 0]], ["car", 0.3, 0.1, 0.1, 0.1, 0.1, [0, 1, 0, 0]]],
           "oth": [["person", 0.5, 0.4, 0.6, 0.05, 0.2], ["person", 0.31, 0.7, 0.7, 0.05, 0.1]]}
    assert sh.frame_boxes(rec) == [(0.5, 0.5, 0.2, 0.2), (0.4, 0.6, 0.05, 0.2)]


def test_box_geometry():
    car = (0.5, 0.5, 0.2, 0.1)                        # bottom edge at 0.55
    nearer = (0.45, 0.55, 0.1, 0.2)                   # in front, covers the left half
    farther = (0.55, 0.5, 0.1, 0.1)                   # same bottom edge (not in front), covers the right half
    copy = (0.5, 0.505, 0.2, 0.1)                     # the same car boxed again: not cover
    g = sh.box_geometry(car, 1000, 500, [car, copy, nearer, farther])
    assert abs(g["cover_front"] - 0.5) < 0.03
    assert abs(g["cover_any"] - 1.0) < 0.03
    assert g["n_front"] == 1
    assert (g["edge_l"], g["edge_r"], g["edge_t"], g["edge_b"]) == (0, 0, 0, 0)
    assert abs(g["log_aspect"] - np.log(200 / 50)) < 1e-3 and abs(g["log_short_px"] - np.log(50)) < 1e-3
    cut = sh.box_geometry((0.95, 0.5, 0.1, 0.2), 1000, 500, [])
    assert cut["edge_r"] == 1 and cut["edge_l"] == 0 and cut["cover_any"] == 0.0


def test_load_scans_keys_by_group_and_frame(tmp_path):
    (tmp_path / "scan").mkdir()
    recs = [{"g": "clip", "f": 0, "t": 0.0, "veh": [], "oth": []}, {"g": "clip", "f": 5, "t": 0.5, "veh": []},
            {"g": "clip", "f": 9, "error": "unreadable"}]
    (tmp_path / "scan" / "argo_heldout.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n\n",
                                                          encoding="utf-8")
    out = sh.load_scans(tmp_path, ["argo_heldout", "roadwork"])
    assert sorted(out) == [("clip", 0), ("clip", 5)]


# ------------------------------------------------------------------ hidden signal
def test_fit_logreg_reaches_the_penalised_optimum():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] - 0.5 * x[:, 1] + 0.3 * rng.normal(size=200) > 0).astype(float)
    w, b = sh.fit_logreg(x, y, l2=1.0)
    p = sh.logreg_score(x, w, b)
    assert np.abs(x.T @ (p - y) + 1.0 * w).max() < 1e-6     # gradient of the penalised loss is zero
    assert abs(np.sum(p - y)) < 1e-6                         # the intercept is not penalised
    assert w[0] > 0 > w[1]
    w0, b0 = sh.fit_logreg(x, y, l2=1e9)                     # all penalty: only the base rate is left
    assert np.abs(w0).max() < 1e-5 and abs(sh.logreg_score(np.zeros((1, 3)), w0, b0)[0] - y.mean()) < 1e-6


def test_average_precision():
    assert sh.average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0]) == pytest.approx((1 + 2 / 3) / 2)
    assert sh.average_precision([0.9, 0.8], [0, 0]) == 0.0
    assert sh.average_precision([0.1, 0.9], [1, 0]) == pytest.approx(0.5)


def test_precision_recall_counts():
    r = sh.precision_recall([0.9, 0.8, 0.7, 0.2], [1, 0, 1, 1], 0.75)
    assert (r["flagged"], r["tp"], r["fp"], r["positives"]) == (2, 1, 1, 3)
    assert r["precision"] == 0.5 and r["recall"] == pytest.approx(0.3333, abs=1e-4)
    assert sh.precision_recall([0.1], [1], 0.5)["precision"] is None


def test_pick_threshold_takes_the_most_recall_at_the_precision():
    s = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    y = [1, 1, 1, 1, 0, 1]
    r = sh.pick_threshold(s, y, min_precision=0.9, min_flagged=2)
    assert r["threshold"] == pytest.approx(0.55) and r["tp"] == 4 and r["fp"] == 0 and r["met_precision"]
    r = sh.pick_threshold(s, y, min_precision=0.8, min_flagged=2)       # 5 of 6 at the lowest cut
    assert r["flagged"] == 6 and r["met_precision"]
    # a cut never splits tied scores
    r = sh.pick_threshold([0.9, 0.9, 0.5], [1, 0, 0], min_precision=0.9, min_flagged=1)
    assert not r["met_precision"] and r["flagged"] == 2
    # too few crops over the precision: the best precision with enough crops
    r = sh.pick_threshold([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0], min_precision=0.95, min_flagged=2)
    assert not r["met_precision"] and r["flagged"] == 3 and r["precision"] == pytest.approx(0.6667, abs=1e-4)


def test_best_precision_at_recall():
    s = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    y = [0, 1, 1, 0, 1, 0, 1]
    assert sh.best_precision_at_recall(s, y, 0.5) == pytest.approx(0.6667, abs=1e-4)  # 2 of the top 3
    assert sh.best_precision_at_recall(s, y, 0.75) == pytest.approx(0.6)               # 3 of the top 5
    assert sh.best_precision_at_recall(s, y, 1.0) == pytest.approx(0.5714, abs=1e-4)   # 4 of all 7
    # a cut never splits tied scores, and no positives gives no answer
    assert sh.best_precision_at_recall([0.9, 0.9, 0.1], [1, 0, 0], 0.5) == pytest.approx(0.5)
    assert sh.best_precision_at_recall([0.9, 0.1], [0, 0], 0.3) is None


def test_oof_scores_never_score_a_fold_with_its_own_crops():
    x = np.arange(10, dtype=float)[:, None]
    y = np.zeros(10)
    folds = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])

    def make(xtr, ytr):
        seen = set(xtr[:, 0].tolist())
        return lambda xte: np.array([float(v in seen) for v in xte[:, 0]])

    assert sh.oof_scores(make, x, y, folds).max() == 0.0


def test_head_linear_matches_the_pca_pipeline():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 12))
    y = (x[:, 0] + x[:, 3] > 0).astype(float)
    h = sh.fit_head(x, y, dims=4, l2=0.5)
    a, c = sh.head_linear(h)
    z = ((x - h["mu"]) @ h["v"]) / h["zs"]
    assert np.allclose(sh.logreg_score(z, h["w"], h["b"]), sh.logreg_score(x, a, c))
    assert np.allclose(sh.head_maker(4, 0.5)(x, y)(x), x @ a + c)             # scored as a logit
    folds = np.arange(60) % 3
    shared = sh.head_oof(x, y, folds, [(4, 0.5), (8, 1.0)])     # one PCA per fold, the same scores
    for g in ((4, 0.5), (8, 1.0)):
        assert np.allclose(shared[g], sh.oof_scores(sh.head_maker(*g), x, y, folds))


def test_standardizer_keeps_constant_columns():
    mu, sd = sh.standardizer(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert mu.tolist() == [2.0, 5.0] and sd.tolist() == [1.0, 1.0]


def test_track_mean_uses_the_track_so_far():
    rows = [{"group": "a", "track": "t1", "frame": "10"}, {"group": "a", "track": "t1", "frame": "20"},
            {"group": "a", "track": "t1", "frame": "5"}, {"group": "b", "track": "t1", "frame": "20"},
            {"group": "a", "track": "", "frame": "0"}]
    out = sh.track_mean(rows, [0.2, 0.8, 0.5, 0.9, 0.3])
    assert out == pytest.approx([0.35, 0.5, 0.5, 0.9, 0.3])


# ------------------------------------------------------------------ replacement rule
def _clips(found, false_clips, with_police=13, without=30):
    return {"police_truth": {"clips_with_police": with_police, "found": found, "missed": [],
                             "clips_without_police": without, "false_clips": [f"c{i}" for i in range(false_clips)]}}


def _crops(calls, rate=None, n=5784):
    """A tools/eval_vehicle.py crops output; ``calls`` is its civilian_called_police list (None: an older output)."""
    row = {"police_recall": 0.7, "civilian_bdd_fpr": rate if rate is not None else 0.0, "civilian_bdd_n": n,
           "civilian_tx_fpr": 0.0, "civilian_tx_n": 303, "ambulance_as_police": 0.01, "fire_as_police": 0.0}
    out = {"per_class": {"police": {"n": 944}, "ambulance": {"n": 554}, "fire": {"n": 416}},
           "at_threshold": {"0.8": row, "0.85": row, "0.9": row}}
    if calls is not None:
        out["civilian_called_police"] = calls
    return out


def _study(base_hidden, new_hidden, floor=0.85):
    def entry(h):
        cell = {"n": 10, "at_floor": 1, "share": 0.1}
        sub = {"visible": cell, "partly_hidden": {"n": 36, "at_floor": h, "share": h / 36}, "not_police": cell}
        return {"test": {"all": sub, "not_borderline": sub, "app_candidates": sub}}
    return {"floor": floor, "models": {"models/vehicle_cls.onnx": entry(base_hidden),
                                       "models/vehicle_v10.onnx": entry(new_hidden)}}


def test_read_name_list_skips_comments(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# header\nbdd_a_1.jpg  # NYPD sedan\n\n  bdd_b_2.jpg\n", encoding="utf-8")
    assert sh.read_name_list(p) == {"bdd_a_1.jpg", "bdd_b_2.jpg"}


def test_civilian_police_calls_from_the_list_or_the_rate():
    calls = [["bdd_a_1.jpg", 0.99], ["tx_b.jpg", 0.95], ["bdd_c_0.jpg", 0.86], ["bdd_d_2.jpg", 0.82]]
    assert sh.civilian_police_calls(_crops(calls), "bdd", 0.85) == 2          # 0.82 is under the floor
    assert sh.civilian_police_calls(_crops(calls), "bdd", 0.8) == 3
    assert sh.civilian_police_calls(_crops(calls), "tx", 0.85) == 1
    assert sh.civilian_police_calls(_crops(calls), "bdd", 0.85, {"bdd_a_1.jpg"}) == 1
    assert sh.civilian_police_calls(_crops(None, rate=0.00052), "bdd", 0.85) == 3   # 0.00052 x 5784
    with pytest.raises(ValueError):                    # an older output cannot leave listed crops out
        sh.civilian_police_calls(_crops(None, rate=0.00052), "bdd", 0.85, {"bdd_a_1.jpg"})
    with pytest.raises(ValueError):                    # no counts at that floor
        sh.civilian_police_calls(_crops(calls), "bdd", 0.5)


def test_model_entry_by_path_or_stem():
    st = _study(2, 3)
    assert sh.model_entry(st, "models/vehicle_v10.onnx") is st["models"]["models/vehicle_v10.onnx"]
    assert sh.model_entry(st, "F:/elsewhere/vehicle_v10.onnx") is st["models"]["models/vehicle_v10.onnx"]
    with pytest.raises(KeyError):
        sh.model_entry(st, "models/vehicle_v11.onnx")


def test_replacement_gate_passes_only_when_every_check_holds():
    base = [_clips(11, 0), _clips(10, 0), _clips(6, 0)]
    good = [_clips(12, 0), _clips(10, 0), _clips(7, 0)]
    calls_base = [["bdd_p_3.jpg", 0.98], ["bdd_q_2.jpg", 0.87]]
    calls_new = calls_base + [["bdd_p_1.jpg", 0.92]]
    res = sh.replacement_gate(base, good, _crops(calls_base), _crops(calls_base), _study(2, 3),
                              "models/vehicle_cls.onnx", "models/vehicle_v10.onnx")
    assert res["passes"] and len(res["checks"]) == 8
    assert [c["check"] for c in res["checks"]][:2] == ["police logs found at 1x", "logs without police reported at 1x"]
    # one more police log missed at 2x, one more false log at 3x, one more BDD call, no gain on hidden police
    for args in ((base, [_clips(12, 0), _clips(9, 0), _clips(7, 0)], calls_base, (2, 3)),
                 (base, [_clips(12, 0), _clips(10, 0), _clips(7, 1)], calls_base, (2, 3)),
                 (base, good, calls_new, (2, 3)),
                 (base, good, calls_base, (2, 2))):
        b, n, calls, hid = args
        r = sh.replacement_gate(b, n, _crops(calls_base), _crops(calls), _study(*hid),
                                "models/vehicle_cls.onnx", "models/vehicle_v10.onnx")
        assert not r["passes"]
        assert sum(not c["ok"] for c in r["checks"]) == 1
    # the listed police cars leave the BDD count; the plain count stays in the report
    r = sh.replacement_gate(base, good, _crops(calls_base), _crops(calls_new), _study(2, 3),
                            "models/vehicle_cls.onnx", "models/vehicle_v10.onnx",
                            not_civilian={"bdd_p_3.jpg", "bdd_q_2.jpg", "bdd_p_1.jpg"})
    assert r["passes"]
    bdd = [c for c in r["checks"] if c["check"].startswith("BDD")][0]
    assert (bdd["of"], bdd["base"], bdd["new"]) == (5781, 0, 0)
    plain = [c for c in r["info"] if c["check"].startswith("BDD")][0]
    assert (plain["base"], plain["new"]) == (2, 3) and "ok" not in plain
    assert "passes every check" in sh.gate_table(r)


def test_replacement_gate_refuses_mismatched_runs():
    base = [_clips(11, 0), _clips(10, 0)]
    with pytest.raises(ValueError):                    # one run per speed-up for each model
        sh.replacement_gate(base, base[:1], _crops([]), _crops([]), _study(2, 3), "models/vehicle_cls.onnx",
                            "models/vehicle_v10.onnx")
    with pytest.raises(ValueError):                    # the runs cover different clips
        sh.replacement_gate(base, [_clips(11, 0), _clips(10, 0, without=29)], _crops([]), _crops([]), _study(2, 3),
                            "models/vehicle_cls.onnx", "models/vehicle_v10.onnx")
    with pytest.raises(ValueError):                    # the score output was made at another floor
        sh.replacement_gate(base, base, _crops([]), _crops([]), _study(2, 3, floor=0.8), "models/vehicle_cls.onnx",
                            "models/vehicle_v10.onnx")


# ------------------------------------------------------------------ paired comparison
def test_mcnemar_p_exact_two_sided():
    assert sh.mcnemar_p(0, 0) == 1.0
    assert sh.mcnemar_p(1, 0) == 1.0                   # one crop either way proves nothing
    assert sh.mcnemar_p(5, 0) == pytest.approx(2 / 32)
    assert sh.mcnemar_p(0, 5) == sh.mcnemar_p(5, 0)
    assert sh.mcnemar_p(31, 6) == pytest.approx(4.13e-5, rel=0.01)


def test_source_bootstrap_resamples_whole_sources():
    up = sh.source_bootstrap({"a": [1, 1], "b": [1], "c": [0, 1]}, draws=500, seed=1)
    assert up["low"] >= 3 and up["no_gain"] == 0          # every source gains, so every draw does
    flat = sh.source_bootstrap({"a": [1, -1], "b": [0], "c": [0]}, draws=500)
    assert flat == {"low": 0, "high": 0, "no_gain": 1.0}
    # one source holds the whole gain: a third of the draws leave it out
    one = sh.source_bootstrap({"a": [1, 1, 1], "b": [0], "c": [0]}, draws=3000, seed=0)
    assert one["low"] == 0 and 0.25 < one["no_gain"] < 0.35
    assert sh.source_bootstrap({"a": [1], "b": [0]}, seed=3) == sh.source_bootstrap({"b": [0], "a": [1]}, seed=3)


def test_paired_table_counts_and_sources(tmp_path):
    split = tmp_path / "split.csv"
    split.write_text("crop_id,split,fold,why,kind,shard_key,label,borderline\n"
                     "1,test,0,hash,k,s1,partly_hidden,0\n2,test,0,hash,k,s1,partly_hidden,1\n"
                     "3,test,0,hash,k,s2,partly_hidden,0\n4,test,0,hash,k,s3,not_police,0\n"
                     "5,train,1,hash,k,s4,partly_hidden,0\n", encoding="utf-8")
    sources = sh.read_sources(split)
    assert sources == {1: "s1", 2: "s1", 3: "s2", 4: "s3", 5: "s4"}
    rows = [{"crop_id": "1", "split": "test", "label": "partly_hidden", "borderline": "0", "pa": "0.9", "pb": "0.95"},
            {"crop_id": "2", "split": "test", "label": "partly_hidden", "borderline": "1", "pa": "0.1", "pb": "0.9"},
            {"crop_id": "3", "split": "test", "label": "partly_hidden", "borderline": "0", "pa": "0.86", "pb": "0.2"},
            {"crop_id": "4", "split": "test", "label": "not_police", "borderline": "0", "pa": "0.5", "pb": "0.85"},
            {"crop_id": "5", "split": "train", "label": "partly_hidden", "borderline": "0", "pa": "0", "pb": "1"}]
    res = {(r["subset"], r["label"]): r for r in sh.paired_table(rows, sources, "pa", "pb", draws=200)}
    ph = res[("all", "partly_hidden")]
    assert (ph["n"], ph["sources"], ph["a"], ph["b"], ph["b_only"], ph["a_only"]) == (3, 2, 2, 2, 1, 1)
    assert ph["mcnemar_p"] == 1.0 and ph["low"] <= 0 <= ph["high"]
    clear = res[("not_borderline", "partly_hidden")]
    assert (clear["n"], clear["a"], clear["b"], clear["b_only"], clear["a_only"]) == (2, 2, 1, 0, 1)
    npol = res[("all", "not_police")]
    assert (npol["a"], npol["b"], npol["b_only"]) == (0, 1, 1)    # 0.85 is at the floor, so it counts
    vis = res[("all", "visible")]
    assert vis["n"] == 0 and "low" not in vis


def test_paired_table_leaves_out_skipped_sources():
    sources = {1: "s1", 2: "s2", 3: "s2"}
    rows = [{"crop_id": "1", "split": "test", "label": "visible", "borderline": "0", "pa": "0.1", "pb": "0.9"},
            {"crop_id": "2", "split": "test", "label": "visible", "borderline": "0", "pa": "0.9", "pb": "0.9"},
            {"crop_id": "3", "split": "test", "label": "visible", "borderline": "0", "pa": "0.1", "pb": "0.1"}]
    full = {(r["subset"], r["label"]): r for r in sh.paired_table(rows, sources, "pa", "pb", draws=50)}
    assert (full[("all", "visible")]["n"], full[("all", "visible")]["b_only"]) == (3, 1)
    cut = {(r["subset"], r["label"]): r for r in sh.paired_table(rows, sources, "pa", "pb", draws=50,
                                                                 skip_sources=["s1"])}
    vis = cut[("all", "visible")]
    assert (vis["n"], vis["sources"], vis["a"], vis["b"], vis["b_only"]) == (2, 1, 1, 1, 0)


# ------------------------------------------------------------------ v8's photographers
def test_author_match_ignores_case_and_punctuation():
    assert sh.author_match("Paul Goyette") == sh.author_match("paul goyette") == "paulgoyette"
    assert sh.author_match("J. Smith-Jones") == "jsmithjones"
    assert sh.author_match("\u2c6e") == "\u2c6e"    # a name with no Latin letters or digits stays itself
    assert sh.author_match("unknown") == sh.author_match("  ") == ""


def test_photo_authors_keys_by_the_cut_stem():
    long = "A" * 90 + ".jpg"
    meta = {"Car 1.jpg": {"author": "Paul Goyette\nmore"}, long: {"author": "Ann"},
            "Car 2.png": {}}
    out = sh.photo_authors(meta)
    assert out["Car 1"] == "Paul Goyette"
    assert out["A" * 80] == "Ann"
    assert out["Car 2"] == "unknown"


def test_v8_author_splits_and_crops():
    photos = {("police", "Car 1"): {"train"}, ("civilian", "Car 3"): {"val"},
              ("police", "Car 1_deg1"): {"train"}, ("police", "Car 9"): {"train"}}
    authors = {"Car 1": "Paul Goyette", "Car 3": "paul goyette", "Car 9": "unknown"}
    seen = sh.v8_author_splits(photos, authors)
    assert seen == {"paulgoyette": {"train", "val"}}
    rows = [{"kind": "commons_photo", "author": "PAUL GOYETTE"}, {"kind": "commons_video", "author": "Ann"},
            {"kind": "bdd", "author": "Paul Goyette"}, {"kind": "commons_photo", "author": "unknown"}]
    assert sh.v8_author_crops(rows, seen) == [rows[0]]

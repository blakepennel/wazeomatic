"""Train and test on the partly hidden police study: split, training set, crop scores and the hidden signal.

    python tools/study_hidden_police.py split                        # <study>/split.csv
    python tools/study_hidden_police.py build --base <datasets>/vehicle_crops --out <datasets>/vehicle_crops_v10
    python tools/study_hidden_police.py score --model models/vehicle_cls.onnx --out runs/eval/study_v8.json
    python tools/study_hidden_police.py features --model models/vehicle_cls.onnx --out runs/eval/study_feat.csv
    python tools/study_hidden_police.py embed --weights runs/classify/vehicle_v8/weights/best.pt --out study_v8.npz
    python tools/study_hidden_police.py hidden --features runs/eval/study_feat.csv --embed study_v8.npz \
        --out runs/eval/hidden.json [--no-test] [--export models/police_hidden_v1.onnx --weights <best.pt>]
    python tools/study_hidden_police.py gate --new-model models/vehicle_v10.onnx --study runs/eval/study_v10.json \
        --base-clips v8_x1.json v8_x2.json v8_x3.json --new-clips v10_x1.json v10_x2.json v10_x3.json \
        --base-crops v8_crops.json --new-crops v10_crops.json [--not-civilian configs/police_in_civilian_val.txt]
    python tools/study_hidden_police.py paired --per-crop runs/eval/study_v10_crops.csv --a vehicle_cls --b vehicle_v10 \
        [--skip-sources runs/eval/v8_authors.txt]
    python tools/study_hidden_police.py v8-authors --v8-crops <v8's crops folder> --out runs/eval/v8_authors.txt

The study (tools/mine_hidden_police.py, ``<datasets>/police_hidden_v1``) holds 1,188 real crops of police vehicles
and of the boxes around them, labelled by hand in three shards (``labels_shard<N>.csv``: ``visible``,
``partly_hidden``, ``not_police`` or ``unusable``, and a ``borderline`` flag).

**split** puts every crop in train, test or skip, by source group (index.csv's ``shard_key``: a ROADWork video, an
Argoverse log, a Commons author or video, a BDD frame), so no source is on both sides:

  * unusable crops are skipped;
  * a group with a crop from a source v8 was trained or validated on (``v8_split`` not ``none``) is train;
  * the held-out Argoverse logs (``argo_heldout``) are test: the clip evaluation runs on the same logs;
  * a group holding more than ``--max-group-share`` of the visible or of the partly hidden crops left to split is
    train, so that no single scene dominates the test set;
  * the rest go by a hash of the group, ``--test-share`` of them to test.

Train groups also get a fold (0 to ``--folds`` - 1, by a second hash) for picking thresholds on train only.

**build** makes the training folder of the next vehicle classifier: v8's set (``--base``, hard links) plus the
study's train crops, police (visible and partly hidden) as ``police`` and the not-police boxes as ``civilian``,
``ambulance`` or ``fire`` (``negative_class``), each with ``--degrade`` degraded copies as for the other dashcam
positives (tools/build_vehicle_crops.py). Partly hidden crops can be repeated (``--hidden-repeat``). ``--occlude P``
adds a synthetically hidden copy (tools/train_classifier.py ``occlude``) of a share P of the police train crops
only. The val folder is v8's, unchanged.

**score** runs vehicle classifiers on the study crops (the 192 px crops resized to the model's input, as
tools/eval_vehicle.py crops does) and gives police recall at the police floor per split and label.

**features** writes one row per crop with the classifier's probabilities and what the frame tells about the box
in the app: the frame edges it touches, its shape and short side in pixels, and how much of it the other
detections cover, all of them and those nearer the camera (from the miner's scan, only boxes at the app's 0.35).

**embed** saves the classifier's pooled 1280 values of every crop (the input of its last linear layer).

**hidden** builds the partly hidden signal on the police crops (visible or partly hidden) of the train split only
and then scores the test split once:

  1. a crop head: PCA of the pooled values and logistic regression, its size and penalty picked by grouped
     5-fold average precision on train; train crops get out-of-fold logits, test crops the full-train head's;
  2. the head's mean logit over the crop's track (the study crops of the same track at or before its frame);
  3. a combined logistic regression over the geometry, the head and its track mean (penalty by train folds);
  4. the signal is the one of the three with the best out-of-fold average precision on train; its cut is the
     lowest one with out-of-fold train precision of ``--min-precision`` or more over 5 crops or more (if none
     reaches it, the cut of the best precision), and the test split is scored once at that cut.

The output also gives the weight norms of the fold heads and of the full head (the cut is picked on the fold heads'
logits and used on the full head's, so it moves when their scales differ) and, per candidate, the best out-of-fold
train precision of any cut at ``--min-recall`` or more.

The signal does not read the vehicle classifier's probabilities, so it does not depend on which classifier ships.
``--no-test`` stops before the test split; ``--export`` writes the head as an ONNX classifier (classes visible,
partly_hidden; its logit is log(p_partly_hidden / p_visible)).

**gate** applies the rule for a new vehicle classifier to replace the shipped one to the outputs of the same checks
run on both: tools/eval_vehicle.py clips --police-truth at each speed-up (at least as many police logs found, no
more logs without police reported), tools/eval_vehicle.py crops (no more BDD civilian crops called police at the
floor) and ``score`` (more held-out partly hidden police crops at the floor). ``--not-civilian`` names civilian
val crops checked by eye to show a police car, which then do not count as BDD false positives; the plain count is
reported too. It prints the numbers and the verdict and exits 1 when the new model fails a check.

**paired** compares two classifiers crop by crop on the test split of a ``score --per-crop`` output, at the floor:
per label, on all crops and on those not borderline, the crops only one of them calls police, the exact McNemar p,
and, since crops of one source are not independent, the difference resampled by whole sources (``--draws``
draws of the test sources with replacement; its 2.5 % and 97.5 % points and the share of draws with no gain).
``--skip-sources`` leaves out the crops of the sources in a list file.

**v8-authors** finds the study crops of Commons photographers that v8 also has other photos from (in
``--v8-crops``, the folder v8 was trained on): ``split`` keeps v8's own photos out of test, not other photos by the
same person, which can be near repeats of the same car. It prints the sources and crops per split and label, and
``--out`` writes the test sources for ``paired --skip-sources``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from wazeomatic.paths import datasets_root  # noqa: E402

LABELS = ("visible", "partly_hidden", "not_police", "unusable")
POLICE = ("visible", "partly_hidden")
POLICE_FLOOR = 0.85          # the shipped report floor for police_vehicle
APP_CONF = 0.35              # the app's detector box threshold: the other boxes a hidden signal can see
HELD_OUT_KINDS = ("argo_heldout",)


# ---------------------------------------------------------------------------------------------- reading
def read_labels(paths: Iterable[Path]) -> dict[int, dict]:
    """crop_id -> {"label", "borderline", "note"} from the labellers' files; refuses unknown labels and repeats."""
    out: dict[int, dict] = {}
    for p in paths:
        with Path(p).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cid = int(row["crop"])
                lab = row["label"].strip()
                if lab not in LABELS:
                    raise ValueError(f"{p}: crop {cid} has label {lab!r}")
                if cid in out:
                    raise ValueError(f"{p}: crop {cid} is labelled twice")
                b = row.get("borderline", "0").strip() or "0"
                if b not in ("0", "1"):
                    raise ValueError(f"{p}: crop {cid} has borderline {b!r}")
                out[cid] = {"label": lab, "borderline": int(b), "note": (row.get("note") or "").strip()}
    return out


def load_study(root: Path) -> list[dict]:
    """index.csv rows with their labels; every crop must have exactly one label."""
    with (root / "index.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = read_labels(sorted(root.glob("labels_shard*.csv")))
    ids = {int(r["crop_id"]) for r in rows}
    if ids != set(labels):
        raise SystemExit(f"labels and index disagree: {len(ids - set(labels))} crops unlabelled, "
                         f"{len(set(labels) - ids)} labels without a crop")
    for r in rows:
        r["crop_id"] = int(r["crop_id"])
        r.update(labels[r["crop_id"]])
    return rows


# ---------------------------------------------------------------------------------------------- split
def unit_hash(key: str, salt: str = "") -> float:
    """A number in [0, 1) fixed by ``key`` and ``salt``."""
    return int(hashlib.md5(f"{salt}|{key}".encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def assign_splits(rows: Sequence[dict], test_share: float = 0.5, seed: int = 0, max_group_share: float = 0.2,
                  folds: int = 5, held_out_kinds: Sequence[str] = HELD_OUT_KINDS) -> dict[int, dict]:
    """crop_id -> {"split": train / test / skip, "fold": train fold or -1, "why": reason}, by group (shard_key).

    The rows need crop_id, kind, shard_key, v8_split and label. See the module docstring for the rules."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["shard_key"]].append(r)
    side: dict[str, tuple[str, str]] = {}
    pool = []
    for key, rs in groups.items():
        if any((r.get("v8_split") or "none") != "none" for r in rs):
            side[key] = ("train", "v8 saw the source")
        elif any(r["kind"] in held_out_kinds for r in rs):
            side[key] = ("test", "clip evaluation logs")
        else:
            pool.append(key)
    totals = Counter(r["label"] for key in pool for r in groups[key])
    for key in pool:
        n = Counter(r["label"] for r in groups[key])
        if any(totals[lab] and n[lab] > max_group_share * totals[lab] for lab in POLICE):
            side[key] = ("train", "large group")
        elif unit_hash(key, f"split{seed}") < test_share:
            side[key] = ("test", "hash")
        else:
            side[key] = ("train", "hash")
    out: dict[int, dict] = {}
    for key, rs in groups.items():
        split, why = side[key]
        fold = int(unit_hash(key, f"fold{seed}") * folds) if split == "train" else -1
        for r in rs:
            if r["label"] == "unusable":
                out[r["crop_id"]] = {"split": "skip", "fold": -1, "why": "unusable"}
            else:
                out[r["crop_id"]] = {"split": split, "fold": fold, "why": why}
    return out


def read_split(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return {int(r["crop_id"]): {"split": r["split"], "fold": int(r["fold"]), "why": r["why"]}
                for r in csv.DictReader(f)}


def cmd_split(args) -> None:
    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    rows = load_study(root)
    sp = assign_splits(rows, args.test_share, args.seed, args.max_group_share, args.folds)
    out = Path(args.out) if args.out else root / "split.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["crop_id", "split", "fold", "why", "kind", "shard_key", "label", "borderline"])
        for r in sorted(rows, key=lambda r: r["crop_id"]):
            s = sp[r["crop_id"]]
            w.writerow([r["crop_id"], s["split"], s["fold"], s["why"], r["kind"], r["shard_key"], r["label"],
                        r["borderline"]])
    print(f"wrote {out}")
    print(json.dumps(split_summary(rows, sp), indent=1))


def split_summary(rows: Sequence[dict], sp: dict[int, dict]) -> dict:
    out: dict = {}
    for split in ("train", "test", "skip"):
        rs = [r for r in rows if sp[r["crop_id"]]["split"] == split]
        out[split] = {"crops": len(rs), "groups": len({r["shard_key"] for r in rs}),
                      "labels": dict(sorted(Counter(r["label"] for r in rs).items())),
                      "kinds": dict(sorted(Counter(r["kind"] for r in rs).items()))}
        if split == "train":
            out[split]["folds"] = dict(sorted(Counter(sp[r["crop_id"]]["fold"] for r in rs).items()))
    out["why"] = dict(sorted(Counter(v["why"] for v in sp.values()).items()))
    return out


# ---------------------------------------------------------------------------------------------- training set
_CIVILIAN = re.compile(r"civilian|taxi|private-hire", re.I)
_AMBULANCE = re.compile(r"ambulance|paramedic|smur", re.I)
_FIRE = re.compile(r"fire (truck|engine|department|district|chief)|airport fire", re.I)
_EMERGENCY = re.compile(r"ambulance|paramedic|smur|medic|\bems\b|fire (truck|engine|department|district|chief)", re.I)
_NEXT_TO = re.compile(r"\b(by|behind|in front|beside|next to|near|passing)\b", re.I)


def negative_class(note: str) -> Optional[str]:
    """Training class of a not-police crop from its note: the first clause, up to a word like "behind" or "by",
    names the boxed vehicle ("white taxi; ambulance behind" is a taxi). civilian, ambulance, fire, or None when an
    emergency vehicle of unclear kind is involved."""
    first = _NEXT_TO.split(re.split(r"[;(]", note or "", maxsplit=1)[0], maxsplit=1)[0]
    if _CIVILIAN.search(first):
        return "civilian"
    if _AMBULANCE.search(first):
        return "ambulance"
    if _FIRE.search(first):
        return "fire"
    if _EMERGENCY.search(note or ""):
        return None
    return "civilian"


def train_class(row: dict) -> Optional[str]:
    """Training class of a study crop: police for visible and partly hidden ones, ``negative_class`` for a not-police
    box unless it is borderline (a horse trailer lettered POLICE, a campus security car: not taught either way)."""
    if row["label"] in POLICE:
        return "police"
    if row["label"] == "not_police" and not int(row.get("borderline", 0)):
        return negative_class(row.get("note", ""))
    return None


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def cmd_build(args) -> None:
    import cv2

    from build_vehicle_crops import degrade
    from train_classifier import occlude

    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    rows = load_study(root)
    sp = read_split(Path(args.split) if args.split else root / "split.csv")
    base, out = Path(args.base), Path(args.out)
    if (out / "done.txt").exists():
        raise SystemExit(f"{out} is already built (delete it to rebuild)")
    n_base = 0
    for split in ("train", "val"):
        for cls_dir in sorted(p for p in (base / split).iterdir() if p.is_dir()):
            dst = out / split / cls_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            for e in os.scandir(cls_dir):
                if e.name.endswith(".jpg"):
                    _link(Path(e.path), dst / e.name)
                    n_base += 1
    rng = random.Random(args.seed)
    counts: Counter = Counter()
    police_crops = []
    for r in sorted(rows, key=lambda r: r["crop_id"]):
        if sp[r["crop_id"]]["split"] != "train":
            continue
        cls = train_class(r)
        if cls is None:
            counts["left out"] += 1
            continue
        im = cv2.imread(str(root / r["crop_file"]))
        if im is None:
            counts["unreadable"] += 1
            continue
        stem = f"hp_{r['crop_id']:04d}"
        reps = args.hidden_repeat if r["label"] == "partly_hidden" else 1
        d = out / "train" / cls
        for k in range(reps):
            tag = "" if k == 0 else f"_r{k}"
            cv2.imwrite(str(d / f"{stem}{tag}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for j in range(args.degrade):
                cv2.imwrite(str(d / f"{stem}{tag}_d{j}.jpg"), degrade(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts[f"{cls} ({r['label']})"] += 1 + args.degrade
        if cls == "police":
            police_crops.append(d / f"{stem}.jpg")
    if args.occlude > 0:
        scenes = []
        sdir = Path(args.occlude_scenes) if args.occlude_scenes else datasets_root() / "scene_weather" / "train" / "clear"
        for e in sorted(os.scandir(sdir), key=lambda e: e.name):
            if e.name.lower().endswith((".jpg", ".png")):
                im = cv2.imread(e.path)
                if im is not None:
                    scenes.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
                if len(scenes) >= 1000:
                    break
        civ = sorted(e.path for e in os.scandir(out / "train" / "civilian") if e.name.endswith(".jpg"))
        rng.shuffle(civ)
        cars = [im for im in (cv2.imread(p) for p in civ[:2000]) if im is not None]
        pol = sorted(e.path for e in os.scandir(out / "train" / "police")
                     if e.name.endswith(".jpg") and "_oc" not in e.name)
        for p in pol:
            if rng.random() >= args.occlude:
                continue
            im = cv2.imread(p)
            if im is None or im.shape[0] != im.shape[1]:
                continue
            occ, kind = occlude(im, rng, cars, scenes)
            q = Path(p)
            cv2.imwrite(str(q.with_name(q.stem + "_oc.jpg")), occ, [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts[f"police occluded ({kind})"] += 1
    note = {"base": str(base), "base_files": n_base, "added": dict(sorted(counts.items())), "degrade": args.degrade,
            "hidden_repeat": args.hidden_repeat, "occlude": args.occlude, "seed": args.seed}
    (out / "done.txt").write_text(json.dumps(note, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(note, indent=1))


# ---------------------------------------------------------------------------------------------- scoring
def crop_probs(model: str, files: Sequence[Path], threads: int = 8) -> dict[str, list]:
    """Class probabilities of each crop file: the stored crop resized to the model's input (INTER_AREA)."""
    import cv2
    import numpy as np

    from wazeomatic.classifiers import OnnxClassifier

    clf = OnnxClassifier(model, threads=threads)
    out: dict[str, list] = {lab: [] for lab in clf.labels}
    for i in range(0, len(files), 64):
        ims = [cv2.imread(str(f)) for f in files[i:i + 64]]
        batch = [cv2.resize(im, (clf.size, clf.size), interpolation=cv2.INTER_AREA) for im in ims]
        p = np.asarray(clf.predict(batch))
        for j, lab in enumerate(clf.labels):
            out[lab] += [float(v) for v in p[:, j]]
    return out


def recall_rows(rows: Sequence[dict], p_police: dict[int, float], floor: float = POLICE_FLOOR) -> dict:
    """Share of crops at or over the floor, by label: recall for police labels, false alarms for not_police."""
    out: dict = {}
    for lab in ("visible", "partly_hidden", "not_police"):
        rs = [r for r in rows if r["label"] == lab]
        hit = [r for r in rs if p_police[r["crop_id"]] >= floor]
        out[lab] = {"n": len(rs), "at_floor": len(hit), "share": round(len(hit) / len(rs), 4) if rs else None}
    return out


def score_table(rows: Sequence[dict], sp: dict[int, dict], p_police: dict[int, float],
                floor: float = POLICE_FLOOR) -> dict:
    """Police recall at the floor on test and train, all crops, without borderline ones, and app candidates only."""
    out: dict = {}
    for split in ("test", "train"):
        rs = [r for r in rows if sp[r["crop_id"]]["split"] == split]
        out[split] = {"all": recall_rows(rs, p_police, floor),
                      "not_borderline": recall_rows([r for r in rs if not r["borderline"]], p_police, floor),
                      "app_candidates": recall_rows([r for r in rs if str(r.get("app_candidate")) == "1"],
                                                    p_police, floor)}
    return out


def cmd_score(args) -> None:
    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    rows = load_study(root)
    sp = read_split(Path(args.split) if args.split else root / "split.csv")
    files = [root / r["crop_file"] for r in rows]
    res: dict = {"floor": args.floor, "models": {}}
    per_crop: dict[int, dict] = {r["crop_id"]: {} for r in rows}
    for model in args.model:
        probs = crop_probs(model, files)
        p_police = {r["crop_id"]: probs["police"][i] for i, r in enumerate(rows)}
        res["models"][model] = score_table(rows, sp, p_police, args.floor)
        for i, r in enumerate(rows):
            per_crop[r["crop_id"]][Path(model).stem] = round(probs["police"][i], 5)
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if args.per_crop:
        with Path(args.per_crop).open("w", encoding="utf-8", newline="") as f:
            names = [Path(m).stem for m in args.model]
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["crop_id", "split", "label", "borderline"] + [f"p_police_{n}" for n in names])
            for r in rows:
                w.writerow([r["crop_id"], sp[r["crop_id"]]["split"], r["label"], r["borderline"]] +
                           [per_crop[r["crop_id"]][n] for n in names])


# ---------------------------------------------------------------------------------------------- features
GEOMETRY = ("edge_l", "edge_r", "edge_t", "edge_b", "log_aspect", "log_short_px", "cover_front", "cover_any",
            "n_front")


def frame_boxes(rec: dict, conf: float = APP_CONF) -> list[tuple]:
    """Every box of a scanned frame at the app's detector threshold, as normalised (cx, cy, w, h)."""
    return [tuple(b[2:6]) for b in list(rec.get("veh", [])) + list(rec.get("oth", [])) if b[1] >= conf]


def box_geometry(box, img_w: int, img_h: int, others: Sequence, dup_iou: float = 0.7) -> dict:
    """What the frame tells about one box: the frame edges it touches, its shape, and how much of it the other
    detections cover (all of them, and those nearer the camera: their bottom edge lower in the frame). A near-copy
    of the box itself (the same car boxed as car and truck) is not cover."""
    import mine_hidden_police as mh

    others = [tuple(o) for o in others if mh.iou(box, o) < dup_iou]
    front = [o for o in others if mh.in_front(box, o)]
    ec = mh.edge_cut(box)
    w_px, h_px = max(1.0, box[2] * img_w), max(1.0, box[3] * img_h)
    return {"edge_l": int("L" in ec), "edge_r": int("R" in ec), "edge_t": int("T" in ec), "edge_b": int("B" in ec),
            "log_aspect": round(math.log(w_px / h_px), 4), "log_short_px": round(math.log(min(w_px, h_px)), 4),
            "cover_front": round(mh.covered_fraction(box, front), 4),
            "cover_any": round(mh.covered_fraction(box, others), 4),
            "n_front": sum(1 for o in front if mh.intersection(box, o) > 0)}


def load_scans(root: Path, kinds: Iterable[str]) -> dict[tuple, dict]:
    """(group, frame) -> scanned frame, from the miner's scan files."""
    recs: dict[tuple, dict] = {}
    for kind in kinds:
        path = root / "scan" / f"{kind}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    if "error" not in r:
                        recs[(r["g"], int(r["f"]))] = r
    return recs


def crop_box(row: dict) -> tuple:
    return tuple(float(row[k]) for k in ("cx", "cy", "bw", "bh"))


def cmd_features(args) -> None:
    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    rows = load_study(root)
    sp = read_split(Path(args.split) if args.split else root / "split.csv")
    recs = load_scans(root, sorted({r["kind"] for r in rows}))
    probs = crop_probs(args.model, [root / r["crop_file"] for r in rows])
    out_rows = []
    missing = 0
    for i, r in enumerate(rows):
        rec = recs.get((r["group"], int(r["frame"])))
        if rec is None:
            missing += 1
        geo = box_geometry(crop_box(r), int(r["img_w"]), int(r["img_h"]), frame_boxes(rec) if rec else [])
        out_rows.append({"crop_id": r["crop_id"], "split": sp[r["crop_id"]]["split"], "fold": sp[r["crop_id"]]["fold"],
                         "label": r["label"], "borderline": r["borderline"], "kind": r["kind"],
                         "group": r["group"], "track": r["track"], "frame": r["frame"],
                         "app_candidate": r["app_candidate"],
                         **{f"p_{lab}": round(probs[lab][i], 5) for lab in probs}, **geo})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {args.out}: {len(out_rows)} crops, {missing} without a scanned frame")


def cmd_embed(args) -> None:
    """The values the classifier's last linear layer reads, for every study crop (index order): the 1280-channel
    map before pooling, averaged over the whole crop (``--grid 1``, what the classifier sees) or over a G x G grid
    of cells (where on the crop each pattern is). The classifier's own probabilities come along, to check the cut
    against the ONNX export."""
    import cv2
    import numpy as np
    import torch

    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    rows = load_study(root)
    net = Embedder(args.weights, args.grid).eval()
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    net.to(dev)
    vecs, probs = [], []
    for i in range(0, len(rows), 64):
        ims = [cv2.resize(cv2.imread(str(root / r["crop_file"])), (args.imgsz, args.imgsz),
                          interpolation=cv2.INTER_AREA) for r in rows[i:i + 64]]
        x = torch.from_numpy(np.stack([im[:, :, ::-1] for im in ims]).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        with torch.no_grad():
            fm = net.feature_map(x.contiguous().to(dev))
            vecs.append(net.pooled(fm).cpu().numpy())
            probs.append(torch.softmax(net.linear(fm.mean((2, 3))), 1).cpu().numpy())
    np.savez(args.out, crop_id=np.array([r["crop_id"] for r in rows]), x=np.concatenate(vecs),
             probs=np.concatenate(probs), grid=np.array(args.grid))
    print(f"wrote {args.out}: {len(rows)} crops x {vecs[0].shape[1]} values")


def _embedder_class():
    import torch

    class _Embedder(torch.nn.Module):
        """An Ultralytics classifier cut before its last linear layer: crop -> the 1280-channel map of its head
        averaged over a ``grid`` x ``grid`` grid of cells (1 = the pooled vector the linear layer reads)."""

        def __init__(self, weights: str, grid: int = 1):
            super().__init__()
            from ultralytics import YOLO

            model = YOLO(weights).model.float()
            self.layers = torch.nn.ModuleList(list(model.model)[:-1])
            head = model.model[-1]
            self.conv, self.linear, self.grid = head.conv, head.linear, grid

        def feature_map(self, x):
            for m in self.layers:
                x = m(x)
            return self.conv(x)

        def pooled(self, fm):
            return torch.nn.functional.adaptive_avg_pool2d(fm, self.grid).flatten(1)

        def forward(self, x):
            return self.pooled(self.feature_map(x))

    return _Embedder


def Embedder(weights: str, grid: int = 1):  # noqa: N802 - the class is made on first use, so torch loads only then
    return _embedder_class()(weights, grid)


# ---------------------------------------------------------------------------------------------- hidden signal
def fit_logreg(x, y, l2: float = 1.0, iters: int = 100):
    """L2-regularised logistic regression by Newton steps; the intercept is not penalised. Returns (w, b)."""
    import numpy as np

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    reg = l2 * np.eye(d + 1)
    reg[-1, -1] = 0.0
    beta = np.zeros(d + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(xb @ beta, -30, 30)))
        g = xb.T @ (p - y) + reg @ beta
        h = (xb * (p * (1 - p))[:, None]).T @ xb + reg + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(h, g)
        beta -= step
        if np.abs(step).max() < 1e-9:
            break
    return beta[:-1], float(beta[-1])


def logreg_score(x, w, b):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float) @ w + b, -30, 30)))


def average_precision(scores, y) -> float:
    """Mean of the precision at each positive, crops ranked by score (ties in input order)."""
    import numpy as np

    order = np.argsort(-np.asarray(scores, float), kind="stable")
    y = np.asarray(y, int)[order]
    if y.sum() == 0:
        return 0.0
    tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def precision_recall(scores, y, thr: float) -> dict:
    import numpy as np

    s, y = np.asarray(scores, float), np.asarray(y, int)
    flag = s >= thr
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    pos = int(y.sum())
    return {"threshold": round(float(thr), 6), "flagged": tp + fp, "tp": tp, "fp": fp, "positives": pos,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None, "recall": round(tp / pos, 4) if pos else None}


def pick_threshold(scores, y, min_precision: float = 0.9, min_flagged: int = 5) -> dict:
    """The lowest cut whose flagged crops (at least ``min_flagged``) have at least ``min_precision`` precision:
    the most recall at that precision. Without one, the cut of the best precision over ``min_flagged`` or more
    crops (``met_precision`` false). Cuts fall only between different scores, halfway between them."""
    import numpy as np

    s, y = np.asarray(scores, float), np.asarray(y, int)
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    k = np.arange(1, len(s) + 1)
    prec = np.cumsum(yy) / k
    distinct = np.r_[ss[1:] < ss[:-1], True]
    ok = distinct & (k >= min_flagged) & (prec >= min_precision)
    if ok.any():
        i, met = int(np.nonzero(ok)[0].max()), True
    else:
        cand = np.nonzero(distinct & (k >= min(min_flagged, len(s))))[0]
        i, met = int(cand[np.argmax(prec[cand])]), False
    thr = (ss[i] + ss[i + 1]) / 2 if i + 1 < len(ss) else ss[i] - 1e-6
    out = precision_recall(s, y, thr)
    out["met_precision"] = met
    return out


def best_precision_at_recall(scores, y, min_recall: float) -> Optional[float]:
    """The best precision of any cut (between different scores) whose recall is ``min_recall`` or more."""
    import numpy as np

    s, y = np.asarray(scores, float), np.asarray(y, int)
    if not y.sum():
        return None
    order = np.argsort(-s, kind="stable")
    ss, tp = s[order], np.cumsum(y[order])
    k = np.arange(1, len(s) + 1)
    ok = np.r_[ss[1:] < ss[:-1], True] & (tp / y.sum() >= min_recall - 1e-12)
    return round(float((tp / k)[ok].max()), 4)


def oof_scores(make, x, y, folds):
    """Out-of-fold scores: each fold scored by ``make(x, y)`` fitted on the other folds."""
    import numpy as np

    out = np.zeros(len(y))
    for k in sorted(set(folds.tolist())):
        te = folds == k
        out[te] = make(x[~te], y[~te])(x[te])
    return out


def _pca(x):
    import numpy as np

    mu = x.mean(0)
    return mu, np.linalg.svd(x - mu, full_matrices=False)[2]


def _head_on(x, y, mu, vt, dims: int, l2: float) -> dict:
    v = vt[:dims].T
    z = (x - mu) @ v
    zs = z.std(0)
    zs[zs < 1e-9] = 1.0
    w, b = fit_logreg(z / zs, y, l2)
    return {"mu": mu, "v": v, "zs": zs, "w": w, "b": b}


def fit_head(x, y, dims: int, l2: float) -> dict:
    """PCA of the crop vectors to ``dims`` components, each scaled to unit spread, then logistic regression."""
    return _head_on(x, y, *_pca(x), dims, l2)


def head_oof(x, y, folds, options) -> dict:
    """Out-of-fold head logits for every (dims, l2) in ``options``, with one PCA per fold."""
    import numpy as np

    out = {g: np.zeros(len(y)) for g in options}
    for k in sorted(set(folds.tolist())):
        te = folds == k
        mu, vt = _pca(x[~te])
        for g in options:
            a, c = head_linear(_head_on(x[~te], y[~te], mu, vt, *g))
            out[g][te] = x[te] @ a + c
    return out


def head_linear(h: dict):
    """The head as one linear layer on the crop vector: logit = a . x + c."""
    a = h["v"] @ (h["w"] / h["zs"])
    return a, float(h["b"] - h["mu"] @ a)


def head_maker(dims: int, l2: float):
    """Fits the head and scores with its logit: a sure head's probabilities tie at 0 and 1, its logits do not."""
    def make(xtr, ytr):
        a, c = head_linear(fit_head(xtr, ytr, dims, l2))
        return lambda xte: xte @ a + c
    return make


def standardizer(x):
    """(mean, spread) of each column of ``x``; a constant column keeps spread 1."""
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-9] = 1.0
    return mu, sd


def comb_maker(l2: float):
    """Logistic regression on standardised columns, scoring with its logit."""
    def make(xtr, ytr):
        mu, sd = standardizer(xtr)
        w, b = fit_logreg((xtr - mu) / sd, ytr, l2)
        return lambda xte: ((xte - mu) / sd) @ w + b
    return make


def track_mean(rows: Sequence[dict], scores) -> list[float]:
    """For each crop, the mean score over the crops of its track (same source and track id) at or before its
    frame; a crop without a track keeps its own score."""
    by_track: dict[tuple, list] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("track"):
            by_track[(r["group"], r["track"])].append(i)
    out = [float(s) for s in scores]
    for members in by_track.values():
        for i in members:
            same = [float(scores[j]) for j in members if int(rows[j]["frame"]) <= int(rows[i]["frame"])]
            out[i] = sum(same) / len(same)
    return out


def export_head(weights: str, a, c: float, out: Path, grid: int = 1, imgsz: int = 160) -> None:
    """The crop head as an ONNX classifier: the classifier's layers up to the pooled vector, then a two-class
    layer (visible, partly_hidden) with softmax, so OnnxClassifier can run it."""
    import numpy as np
    import torch

    net = Embedder(weights, grid).eval()

    class _Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = net
            self.fc = torch.nn.Linear(len(a), 2)
            with torch.no_grad():
                self.fc.weight.copy_(torch.from_numpy(np.stack([np.zeros(len(a)), a]).astype(np.float32)))
                self.fc.bias.copy_(torch.tensor([0.0, c], dtype=torch.float32))

        def forward(self, x):
            return torch.softmax(self.fc(self.body(x)), 1)

    model = _Head().eval()
    torch.onnx.export(model, torch.zeros(1, 3, imgsz, imgsz), str(out), input_names=["images"],
                      output_names=["output0"], dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
                      opset_version=17, dynamo=False)
    out.with_suffix(".labels.txt").write_text("visible\npartly_hidden\n", encoding="utf-8")


def cmd_hidden(args) -> None:
    import numpy as np

    with Path(args.features).open(encoding="utf-8", newline="") as f:
        feat = list(csv.DictReader(f))
    emb = np.load(args.embed)
    if [int(r["crop_id"]) for r in feat] != emb["crop_id"].tolist():
        raise SystemExit("the features and the crop vectors list different crops")
    keep = [i for i, r in enumerate(feat) if r["split"] in ("train", "test")]
    rows = [feat[i] for i in keep]
    e = emb["x"][keep]
    tr_all = np.array([r["split"] == "train" for r in rows])
    fold_all = np.array([int(r["fold"]) for r in rows])
    pol = np.array([r["label"] in POLICE for r in rows])
    y_all = np.array([int(r["label"] == "partly_hidden") for r in rows])
    tr, te = tr_all & pol, ~tr_all & pol
    res: dict = {"population": "crops labelled visible or partly_hidden; positive = partly_hidden",
                 "train": {"crops": int(tr.sum()), "partly_hidden": int(y_all[tr].sum())},
                 "test": {"crops": int(te.sum()), "partly_hidden": int(y_all[te].sum())},
                 "min_precision": args.min_precision, "min_recall": args.min_recall, "min_flagged": args.min_flagged}
    # 1. the crop head on the classifier's pooled vector, size and penalty by train-fold average precision;
    #    every score below is a logit
    options = [(k, l2) for k in args.head_dims for l2 in args.head_l2]
    cv = {g: average_precision(v, y_all[tr]) for g, v in head_oof(e[tr], y_all[tr], fold_all[tr], options).items()}
    dims, l2h = max(options, key=lambda g: (round(cv[g], 6), -g[0], g[1]))
    res["head"] = {"cv_average_precision": {f"{k}/{l}": round(v, 4) for (k, l), v in cv.items()},
                   "dims": dims, "l2": l2h}
    # head scores of every kept crop: train crops from the model of the other folds, test crops from the full one;
    # the weight norms show whether the fold heads and the full head share a logit scale (a cut moves between them)
    hs, norms = np.zeros(len(rows)), []
    for k in sorted(set(fold_all[tr_all].tolist())):
        fit, part = tr & (fold_all != k), tr_all & (fold_all == k)
        ak, ck = head_linear(fit_head(e[fit], y_all[fit], dims, l2h))
        hs[part] = e[part] @ ak + ck
        norms.append(round(float(np.linalg.norm(ak)), 2))
    a, c = head_linear(fit_head(e[tr], y_all[tr], dims, l2h))
    hs[~tr_all] = e[~tr_all] @ a + c
    res["head"]["weight_norm"] = {"folds": norms, "full": round(float(np.linalg.norm(a)), 2)}
    htm = np.array(track_mean(rows, hs))
    # 2. the combined signal: logistic regression over the frame geometry, the head and its mean along the track
    names = list(GEOMETRY) + ["head", "head_track_mean"]
    x = np.c_[np.array([[float(r[n]) for n in GEOMETRY] for r in rows]), hs, htm]
    cvc = {l2: average_precision(oof_scores(comb_maker(l2), x[tr], y_all[tr], fold_all[tr]), y_all[tr])
           for l2 in args.comb_l2}
    l2c = max(args.comb_l2, key=lambda v: (round(cvc[v], 6), v))
    s_tr = oof_scores(comb_maker(l2c), x[tr], y_all[tr], fold_all[tr])
    mu, sd = standardizer(x[tr])
    w, b = fit_logreg((x[tr] - mu) / sd, y_all[tr], l2c)
    res["combined"] = {"features": names, "cv_average_precision": {str(k): round(v, 4) for k, v in cvc.items()},
                       "l2": l2c,
                       "model": {"mean": dict(zip(names, np.round(mu, 5).tolist())),
                                 "spread": dict(zip(names, np.round(sd, 5).tolist())),
                                 "weights": dict(zip(names, np.round(w, 5).tolist())), "bias": round(b, 5)}}
    # 3. the signal: the candidate with the best out-of-fold average precision on train, cut on train
    train_s = {"head": hs[tr], "head_track_mean": htm[tr], "combined": s_tr}
    ap_tr = {n: average_precision(v, y_all[tr]) for n, v in train_s.items()}
    chosen = max(ap_tr, key=lambda n: (round(ap_tr[n], 6), n == "combined"))
    cuts = {n: pick_threshold(v, y_all[tr], args.min_precision, args.min_flagged) for n, v in train_s.items()}
    geo = {"cover_front": x[:, names.index("cover_front")], "cover_any": x[:, names.index("cover_any")]}
    cuts.update({n: pick_threshold(v[tr], y_all[tr], args.min_precision, args.min_flagged) for n, v in geo.items()})
    res["signal"] = {"chosen": chosen, "train_oof_average_precision": {n: round(v, 4) for n, v in ap_tr.items()},
                     "train_oof_best_precision_at_min_recall": {
                         n: best_precision_at_recall(v, y_all[tr], args.min_recall) for n, v in train_s.items()},
                     "train_oof": cuts[chosen], "other_train": {n: v for n, v in cuts.items() if n != chosen}}
    if args.export:
        export_head(args.weights, a, c, Path(args.export), int(emb["grid"]) if "grid" in emb else 1)
        res["export"] = {"path": str(args.export), "head_logit_cut": cuts["head"]["threshold"]}
    if not args.no_test:
        y_te = y_all[te]
        test_s = {"head": hs[te], "head_track_mean": htm[te], "combined": ((x[te] - mu) / sd) @ w + b}
        test_s.update({n: v[te] for n, v in geo.items()})
        s_te, thr = test_s[chosen], cuts[chosen]["threshold"]
        not_border = np.array([not int(r["borderline"]) for r in rows])[te]
        at_floor = np.array([float(r["p_police"]) >= POLICE_FLOOR for r in rows])[te]
        test = precision_recall(s_te, y_te, thr)
        res["signal"].update({"test": test, "test_average_precision": round(average_precision(s_te, y_te), 4),
                              "test_not_borderline": precision_recall(s_te[not_border], y_te[not_border], thr),
                              "test_at_police_floor": precision_recall(s_te[at_floor], y_te[at_floor], thr),
                              "other_test": {n: precision_recall(v, y_te, cuts[n]["threshold"])
                                             for n, v in test_s.items() if n != chosen}})
        ok = (test["precision"] is not None and test["precision"] >= args.min_precision
              and test["recall"] is not None and test["recall"] >= args.min_recall)
        res["decision"] = {"passes": bool(ok), "rule": f"the chosen signal: precision >= {args.min_precision} at "
                           f"recall >= {args.min_recall} on the test split, cut picked on train folds"}
        if args.scores:
            with Path(args.scores).open("w", encoding="utf-8", newline="") as f:
                wr = csv.writer(f, lineterminator="\n")
                wr.writerow(["crop_id", "split", "label", "borderline", "signal_logit"])
                for part, mask, sc in (("train_oof", tr, train_s[chosen]), ("test", te, s_te)):
                    for r, v in zip([r for r, m in zip(rows, mask) if m], sc):
                        wr.writerow([r["crop_id"], part, r["label"], r["borderline"], round(float(v), 5)])
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- replacement rule
CIVILIAN_SOURCES = (("bdd", "BDD civilian crops"), ("oc", "Open Images civilian photos"),
                    ("cm", "Commons look-alikes"), ("tx", "Commons taxis"), ("mn", "Argoverse look-alike crops"),
                    ("mt", "Argoverse look-alike track frames"))


def read_name_list(path: Path) -> set[str]:
    """The names in a list file: one per line, ``#`` starts a comment."""
    out = set()
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        name = ln.split("#", 1)[0].strip()
        if name:
            out.add(name)
    return out


def civilian_police_calls(crops: dict, prefix: str, floor: float = POLICE_FLOOR,
                          not_civilian: Iterable[str] = ()) -> int:
    """Civilian val crops of one source (file name prefix) that a model calls police at the floor, from a
    tools/eval_vehicle.py crops output, less the crops listed as showing a police car. Counted from the output's
    crop list when it has one, else from its rate (an older output; it cannot leave listed crops out)."""
    if str(floor) not in crops["at_threshold"]:
        raise ValueError(f"the crops eval has no counts at {floor}")
    skip = set(not_civilian)
    calls = crops.get("civilian_called_police")
    if calls is not None:
        return sum(1 for name, p in calls if name.startswith(prefix + "_") and p >= floor and name not in skip)
    if skip:
        raise ValueError("the crops eval lists no crops (civilian_called_police): run tools/eval_vehicle.py crops again")
    row = crops["at_threshold"][str(floor)]
    return round(row[f"civilian_{prefix}_fpr"] * row[f"civilian_{prefix}_n"])


def model_entry(study: dict, model: str) -> dict:
    """A model's entry in a ``score`` output, by its path or, failing that, by its file stem."""
    models = study["models"]
    if model in models:
        return models[model]
    hits = [k for k in models if Path(k).stem == Path(model).stem]
    if len(hits) != 1:
        raise KeyError(f"{model} is not in the score output ({', '.join(models)})")
    return models[hits[0]]


def replacement_gate(base_clips: Sequence[dict], new_clips: Sequence[dict], base_crops: dict, new_crops: dict,
                     study: dict, base_model: str, new_model: str, floor: float = POLICE_FLOOR,
                     not_civilian: Iterable[str] = (), speeds: Optional[Sequence[float]] = None) -> dict:
    """Every check of the replacement rule (``checks``, each with ``ok``), the other numbers of the same runs
    (``info``) and the verdict (``passes``: every check ok)."""
    if len(base_clips) != len(new_clips) or not base_clips:
        raise ValueError("give one clip run per speed-up for each model, in the same order")
    speeds = list(speeds) if speeds else list(range(1, len(base_clips) + 1))
    if len(speeds) != len(base_clips):
        raise ValueError("give one speed-up per clip run")
    if abs(float(study.get("floor", -1.0)) - floor) > 1e-9:
        raise ValueError(f"the score output was made at the floor {study.get('floor')}, not {floor}")
    skip = sorted(set(not_civilian))
    checks: list[dict] = []
    info: list[dict] = []

    def row(where: list, name: str, of, base, new, ok=None) -> None:
        where.append({"check": name, "of": of, "base": base, "new": new, **({} if ok is None else {"ok": bool(ok)})})

    for k, a, b in zip(speeds, base_clips, new_clips):
        ta, tb = a["police_truth"], b["police_truth"]
        if (ta["clips_with_police"], ta["clips_without_police"]) != (tb["clips_with_police"], tb["clips_without_police"]):
            raise ValueError(f"the {k:g}x runs cover different clips")
        row(checks, f"police logs found at {k:g}x", ta["clips_with_police"], ta["found"], tb["found"],
            tb["found"] >= ta["found"])
        fa, fb = len(ta["false_clips"]), len(tb["false_clips"])
        row(checks, f"logs without police reported at {k:g}x", ta["clips_without_police"], fa, fb, fb <= fa)
    n_bdd = base_crops["at_threshold"][str(floor)]["civilian_bdd_n"]
    raw = civilian_police_calls(base_crops, "bdd", floor), civilian_police_calls(new_crops, "bdd", floor)
    if skip:
        kept = (civilian_police_calls(base_crops, "bdd", floor, skip),
                civilian_police_calls(new_crops, "bdd", floor, skip))
        n_listed = sum(1 for s in skip if s.startswith("bdd_"))
        row(checks, f"BDD civilian crops called police, less the {n_listed} listed as police cars",
            n_bdd - n_listed, kept[0], kept[1], kept[1] <= kept[0])
        row(info, "BDD civilian crops called police, as filed", n_bdd, raw[0], raw[1])
    else:
        row(checks, "BDD civilian crops called police", n_bdd, raw[0], raw[1], raw[1] <= raw[0])
    sa, sb = model_entry(study, base_model)["test"], model_entry(study, new_model)["test"]
    pa, pb = sa["all"]["partly_hidden"], sb["all"]["partly_hidden"]
    row(checks, "held-out partly hidden police called police", pa["n"], pa["at_floor"], pb["at_floor"],
        pb["at_floor"] > pa["at_floor"])
    for subset, what in (("all", "held-out"), ("not_borderline", "held-out, not borderline")):
        for lab, name in (("visible", "visible police called police"), ("partly_hidden", "partly hidden police "
                          "called police"), ("not_police", "not-police boxes called police")):
            if subset == "all" and lab == "partly_hidden":
                continue
            row(info, f"{what} {name}", sa[subset][lab]["n"], sa[subset][lab]["at_floor"],
                sb[subset][lab]["at_floor"])
    for prefix, name in CIVILIAN_SOURCES[1:]:
        key = f"civilian_{prefix}_n"
        if key in base_crops["at_threshold"][str(floor)]:
            row(info, f"{name} called police", base_crops["at_threshold"][str(floor)][key],
                civilian_police_calls(base_crops, prefix, floor), civilian_police_calls(new_crops, prefix, floor))
    ta_, tb_ = base_crops["at_threshold"][str(floor)], new_crops["at_threshold"][str(floor)]
    row(info, "val police crops called police (share)", base_crops["per_class"]["police"]["n"],
        ta_["police_recall"], tb_["police_recall"])
    for other in ("ambulance", "fire"):
        if f"{other}_as_police" in ta_:
            row(info, f"val {other} crops called police (share)", base_crops["per_class"][other]["n"],
                ta_[f"{other}_as_police"], tb_[f"{other}_as_police"])
    return {"floor": floor, "base": base_model, "new": new_model, "not_civilian": skip, "checks": checks,
            "info": info, "passes": all(c["ok"] for c in checks)}


def gate_table(res: dict) -> str:
    """The gate's numbers as a Markdown table."""
    lines = [f"| at the police floor {res['floor']:g} | of | {Path(res['base']).stem} | {Path(res['new']).stem} | |",
             "|---|---|---|---|---|"]
    for r in res["checks"]:
        lines.append(f"| {r['check']} | {r['of']} | {r['base']} | {r['new']} | {'ok' if r['ok'] else 'fails'} |")
    for r in res["info"]:
        lines.append(f"| {r['check']} | {r['of']} | {r['base']} | {r['new']} | |")
    lines.append(f"\n{Path(res['new']).stem} {'passes every check' if res['passes'] else 'fails at least one check'}")
    return "\n".join(lines)


def cmd_gate(args) -> None:
    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8"))

    res = replacement_gate([load(p) for p in args.base_clips], [load(p) for p in args.new_clips],
                           load(args.base_crops), load(args.new_crops), load(args.study), args.base_model,
                           args.new_model, args.floor, read_name_list(Path(args.not_civilian)) if args.not_civilian
                           else (), args.speeds)
    print(gate_table(res))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    raise SystemExit(0 if res["passes"] else 1)


# ---------------------------------------------------------------------------------------------- paired comparison
def mcnemar_p(gains: int, losses: int) -> float:
    """Exact two-sided McNemar p of ``gains`` against ``losses`` crops that only one of two models gets."""
    n = gains + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2 ** n)


def source_bootstrap(diffs: dict, draws: int = 5000, seed: int = 0) -> dict:
    """Resample whole sources. ``diffs`` maps each source to its crops' differences (+1: only the second model calls
    the crop police, -1: only the first). The 2.5 % and 97.5 % points of the summed difference over ``draws`` draws
    of as many sources with replacement, and the share of draws with no gain (a sum of 0 or less)."""
    keys = sorted(diffs)
    sums = [sum(diffs[k]) for k in keys]
    rng = random.Random(seed)
    totals = sorted(sum(sums[rng.randrange(len(keys))] for _ in keys) for _ in range(draws))
    return {"low": totals[int(0.025 * draws)], "high": totals[int(0.975 * draws) - 1],
            "no_gain": round(sum(t <= 0 for t in totals) / draws, 4)}


def read_sources(path: Path) -> dict[int, str]:
    """crop_id -> source (shard_key) from a ``split`` output."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        return {int(r["crop_id"]): r["shard_key"] for r in csv.DictReader(f)}


def paired_table(rows: Sequence[dict], sources: dict[int, str], col_a: str, col_b: str, floor: float = POLICE_FLOOR,
                 split: str = "test", draws: int = 5000, seed: int = 0,
                 skip_sources: Iterable[str] = ()) -> list[dict]:
    """Model b against model a on one split's crops (``score --per-crop`` rows), crop by crop at the floor, per label,
    on all crops and on those not borderline: how many each calls police, the crops only one of them does, the
    exact McNemar p (which treats crops as independent) and the source bootstrap of the difference. The crops of
    ``skip_sources`` are left out."""
    skip = set(skip_sources)
    out = []
    for subset in ("all", "not_borderline"):
        for lab in ("visible", "partly_hidden", "not_police"):
            rs = [r for r in rows if r["split"] == split and r["label"] == lab
                  and (subset == "all" or str(r["borderline"]) == "0") and sources[int(r["crop_id"])] not in skip]
            diffs: dict[str, list[int]] = defaultdict(list)
            n_a = n_b = gains = losses = 0
            for r in rs:
                a, b = float(r[col_a]) >= floor, float(r[col_b]) >= floor
                n_a, n_b = n_a + a, n_b + b
                gains, losses = gains + (b and not a), losses + (a and not b)
                diffs[sources[int(r["crop_id"])]].append(int(b) - int(a))
            row = {"subset": subset, "label": lab, "n": len(rs), "sources": len(diffs), "a": n_a, "b": n_b,
                   "b_only": gains, "a_only": losses, "mcnemar_p": mcnemar_p(gains, losses)}
            if diffs:
                row.update(source_bootstrap(diffs, draws, seed))
            out.append(row)
    return out


def cmd_paired(args) -> None:
    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    sources = read_sources(Path(args.split) if args.split else root / "split.csv")
    with Path(args.per_crop).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    col_a, col_b = f"p_police_{args.a}", f"p_police_{args.b}"
    for c in (col_a, col_b):
        if rows and c not in rows[0]:
            raise SystemExit(f"{args.per_crop} has no column {c}")
    skip = sorted(read_name_list(Path(args.skip_sources))) if args.skip_sources else []
    res = paired_table(rows, sources, col_a, col_b, args.floor, "test", args.draws, args.seed, skip)
    if skip:
        print(f"leaving out the crops of {len(skip)} sources listed in {args.skip_sources}")
    print(f"| held-out crops at {args.floor:g} | n | sources | {args.a} | {args.b} | only {args.b} | "
          f"only {args.a} | McNemar p | {args.b} minus {args.a}, 95 % of draws | no gain |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        boot = f"{r['low']:+d} to {r['high']:+d}" if "low" in r else ""
        print(f"| {r['label']}{', not borderline' if r['subset'] == 'not_borderline' else ''} | {r['n']} | "
              f"{r['sources']} | {r['a']} | {r['b']} | {r['b_only']} | {r['a_only']} | {r['mcnemar_p']:.2g} | "
              f"{boot} | {r.get('no_gain', '')} |")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"a": args.a, "b": args.b, "floor": args.floor, "draws": args.draws,
                                              "seed": args.seed, "skip_sources": skip, "rows": res}, indent=1),
                                  encoding="utf-8")


# ---------------------------------------------------------------------------------------------- v8's photographers
def photo_authors(meta: dict[str, dict]) -> dict[str, str]:
    """Photo name as v8's Commons crops carry it (the file stem cut to 80) -> its author, cleaned as
    tools/mine_hidden_police.py cleans the study's (index.csv ``author``). ``meta``: file name -> meta.jsonl record."""
    import mine_hidden_police as mh

    out: dict[str, str] = {}
    for file, m in meta.items():
        out.setdefault(Path(file).stem[:80], mh.clean_author(m.get("author", "")))
    return out


def author_match(author: str) -> str:
    """An author's name as v8-authors compares it: its lower-case letters and digits, as the study's source keys are
    made, or the name itself when that leaves nothing (a name in another script); "" for an unknown author."""
    if author.strip() in ("", "unknown"):
        return ""
    return re.sub(r"[^a-z0-9]+", "", author.lower()) or author.strip()


def v8_author_splits(photos: dict, authors: dict[str, str]) -> dict[str, set]:
    """Commons author (``author_match``) -> the v8 splits that hold a crop of one of the author's photos. ``photos``
    is tools/mine_hidden_police.py's V8Index.photo ((class folder, photo name) -> splits). Names that are no photo's
    (the index also files each degraded copy under its own name) and unknown authors are left out."""
    out: dict[str, set] = defaultdict(set)
    for (_, name), splits in photos.items():
        key = author_match(authors.get(name[:80], ""))
        if key:
            out[key] |= set(splits)
    return dict(out)


def v8_author_crops(rows: Sequence[dict], seen: dict[str, set]) -> list[dict]:
    """The study crops (index.csv rows) of Commons photos and videos whose author v8 has photos from (``seen``)."""
    return [r for r in rows if str(r["kind"]).startswith("commons") and author_match(r["author"]) in seen]


def cmd_v8_authors(args) -> None:
    import mine_hidden_police as mh

    root = Path(args.study) if args.study else datasets_root() / "police_hidden_v1"
    v8 = mh.V8Index.load(Path(args.v8_crops))
    if not v8.photo:
        raise SystemExit(f"no Commons crops under {args.v8_crops}: pass the folder v8 was trained on")
    commons = Path(args.commons) if args.commons else datasets_root() / "commons_vehicles"
    meta: dict[str, dict] = {}
    for p in sorted(commons.glob("*/meta.jsonl")):
        for file, m in mh.read_meta_jsonl(p).items():
            meta.setdefault(file, m)
    seen = v8_author_splits(v8.photo, photo_authors(meta))
    sp = read_split(root / "split.csv")
    hits = v8_author_crops(load_study(root), seen)
    summary: dict = {"v8_commons_authors": len(seen)}
    for split in ("train", "test"):
        rs = [r for r in hits if sp[r["crop_id"]]["split"] == split]
        summary[split] = {"sources": len({r["shard_key"] for r in rs}), "crops": len(rs),
                          "crops_by_label": dict(Counter(r["label"] + (" borderline" if r["borderline"] else "")
                                                         for r in rs))}
    print(json.dumps(summary, indent=1))
    if args.out:
        keys = sorted({r["shard_key"] for r in hits if sp[r["crop_id"]]["split"] == "test"})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        lines = ["# test sources whose Commons author has photos in v8's training or val folders (v8-authors)"] + keys
        Path(args.out).write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split", help="assign every crop to train, test or skip")
    sp.add_argument("--study", help="study folder (default <datasets>/police_hidden_v1)")
    sp.add_argument("--out", help="default <study>/split.csv")
    sp.add_argument("--test-share", type=float, default=0.5)
    sp.add_argument("--max-group-share", type=float, default=0.2)
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument("--seed", type=int, default=0)
    bp = sub.add_parser("build", help="v8's training folder plus the study's train crops")
    bp.add_argument("--study")
    bp.add_argument("--split", help="default <study>/split.csv")
    bp.add_argument("--base", required=True, help="the image-folder set v8 was trained on")
    bp.add_argument("--out", required=True)
    bp.add_argument("--degrade", type=int, default=3, help="degraded copies of each study crop")
    bp.add_argument("--hidden-repeat", type=int, default=1, help="copies of each partly hidden crop (each degraded)")
    bp.add_argument("--occlude", type=float, default=0.0,
                    help="share of the police train crops that also get a synthetically hidden copy")
    bp.add_argument("--occlude-scenes", help="road-scene frames for the texture (default scene_weather/train/clear)")
    bp.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score", help="police recall of classifiers on the study crops")
    sc.add_argument("--study")
    sc.add_argument("--split")
    sc.add_argument("--model", nargs="+", default=["models/vehicle_cls.onnx"])
    sc.add_argument("--floor", type=float, default=POLICE_FLOOR)
    sc.add_argument("--out")
    sc.add_argument("--per-crop", help="CSV of every crop's police score per model")
    fp = sub.add_parser("features", help="classifier probabilities and frame geometry of every crop")
    fp.add_argument("--study")
    fp.add_argument("--split")
    fp.add_argument("--model", default="models/vehicle_cls.onnx")
    fp.add_argument("--out", required=True, help="CSV")
    ep = sub.add_parser("embed", help="the classifier's pooled vector of every crop")
    ep.add_argument("--study")
    ep.add_argument("--weights", required=True, help="the classifier's .pt (runs/classify/<name>/weights/best.pt)")
    ep.add_argument("--imgsz", type=int, default=160)
    ep.add_argument("--grid", type=int, default=1, help="average the head's map over G x G cells (1 = pooled)")
    ep.add_argument("--cpu", action="store_true")
    ep.add_argument("--out", required=True, help=".npz")
    hp = sub.add_parser("hidden", help="fit the partly hidden signal on train, test it once")
    hp.add_argument("--features", required=True)
    hp.add_argument("--embed", required=True)
    hp.add_argument("--weights", help="the classifier's .pt, for --export")
    hp.add_argument("--head-dims", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    hp.add_argument("--head-l2", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    hp.add_argument("--comb-l2", type=float, nargs="+", default=[1.0, 10.0, 100.0, 1000.0])
    hp.add_argument("--min-precision", type=float, default=0.9)
    hp.add_argument("--min-recall", type=float, default=0.3)
    hp.add_argument("--min-flagged", type=int, default=5)
    hp.add_argument("--no-test", action="store_true", help="fit and pick on train only; do not score the test split")
    hp.add_argument("--export", help="write the crop head as an ONNX classifier here (needs --weights)")
    hp.add_argument("--out")
    hp.add_argument("--scores", help="CSV of every police crop's hidden score (train out of fold, test)")
    gp = sub.add_parser("gate", help="the rule for a new vehicle classifier to replace the shipped one")
    gp.add_argument("--base-clips", nargs="+", required=True,
                    help="tools/eval_vehicle.py clips --police-truth outputs of the shipped model, one per speed-up")
    gp.add_argument("--new-clips", nargs="+", required=True, help="the same runs of the new model, in the same order")
    gp.add_argument("--speeds", type=float, nargs="+", help="the speed-up of each clip run (default 1 2 3 ...)")
    gp.add_argument("--base-crops", required=True, help="tools/eval_vehicle.py crops output of the shipped model")
    gp.add_argument("--new-crops", required=True)
    gp.add_argument("--study", required=True, help="``score`` output holding both models")
    gp.add_argument("--base-model", default="models/vehicle_cls.onnx")
    gp.add_argument("--new-model", required=True)
    gp.add_argument("--not-civilian", help="list of civilian val crops checked by eye to show a police car "
                                           "(configs/police_in_civilian_val.txt)")
    gp.add_argument("--floor", type=float, default=POLICE_FLOOR)
    gp.add_argument("--out", help="write the numbers and the verdict as JSON here")
    pp = sub.add_parser("paired", help="two classifiers crop by crop on the held-out crops, resampled by source")
    pp.add_argument("--per-crop", required=True, help="``score --per-crop`` output holding both models")
    pp.add_argument("--a", default="vehicle_cls", help="file stem of the first model (default the shipped one)")
    pp.add_argument("--b", required=True, help="file stem of the second model")
    pp.add_argument("--study")
    pp.add_argument("--split", help="default <study>/split.csv")
    pp.add_argument("--floor", type=float, default=POLICE_FLOOR)
    pp.add_argument("--draws", type=int, default=5000)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--skip-sources", help="list of sources (shard_key, one a line) whose crops are left out, "
                                           "such as a ``v8-authors`` output")
    pp.add_argument("--out")
    vp = sub.add_parser("v8-authors", help="the study sources whose Commons author v8 also has photos from")
    vp.add_argument("--study")
    vp.add_argument("--v8-crops", required=True, help="the crops folder v8 was trained on (as for "
                                                      "tools/mine_hidden_police.py --v8-crops)")
    vp.add_argument("--commons", help="the Commons photo folders with meta.jsonl (default <datasets>/commons_vehicles)")
    vp.add_argument("--out", help="write the test sources found, one a line (for paired --skip-sources)")
    args = ap.parse_args(argv)
    if args.cmd == "hidden" and args.export and not args.weights:
        ap.error("--export needs --weights")
    {"split": cmd_split, "build": cmd_build, "score": cmd_score, "features": cmd_features, "embed": cmd_embed,
     "hidden": cmd_hidden, "gate": cmd_gate, "paired": cmd_paired, "v8-authors": cmd_v8_authors}[args.cmd](args)


if __name__ == "__main__":
    main()

"""Wiring tests: the defaults a user actually gets from the command-line tools, and how a run
that dies is told apart from one that finished."""
import sys
from pathlib import Path

import numpy as np
import pytest

from wazeomatic import run_video
from wazeomatic.build import DetectorSpec, build_detectors, build_hazard_detector
from wazeomatic.fusion import parse_class_thresholds
from wazeomatic.pipeline import Pipeline
from wazeomatic.report_manager import DEFAULT_LABEL_FLOORS, ReportConfig, ReportManager, default_label_floor_spec
from wazeomatic.schema import Detection
from wazeomatic.sinks import AdbBroadcastSink, build_sinks
from wazeomatic.sources import Frame, Prefetch, SourceError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def test_cli_default_keeps_the_shipped_label_floors():
    args = run_video.build_parser().parse_args(["clip.mp4"])
    assert parse_class_thresholds(args.report_class_conf) == DEFAULT_LABEL_FLOORS
    assert parse_class_thresholds(default_label_floor_spec()) == DEFAULT_LABEL_FLOORS
    # an empty string is the way to ask for no floors at all
    args = run_video.build_parser().parse_args(["clip.mp4", "--report-class-conf", ""])
    assert parse_class_thresholds(args.report_class_conf) == {}


def test_cli_default_report_config_rejects_a_weak_pothole():
    args = run_video.build_parser().parse_args(["clip.mp4"])
    cfg = ReportConfig(min_confidence=args.report_conf, global_cooldown_s=0,
                       min_confidence_by_label=parse_class_thresholds(args.report_class_conf))
    rm = ReportManager(cfg, clock=lambda: 1000.0)
    weak = Detection("pothole", 0.42, (0.5, 0.5, 0.1, 0.1))   # above the 0.40 floor, below the pothole floor
    assert [e for i in range(4) for e in rm.update([weak], frame_index=i)] == []
    cone = Detection("cone", 0.42, (0.5, 0.5, 0.1, 0.1))
    assert len([e for i in range(4, 8) for e in rm.update([cone], frame_index=i)]) == 1


def test_eval_events_default_keeps_the_shipped_label_floors():
    import eval_events
    args = eval_events.build_parser().parse_args([])
    assert parse_class_thresholds(args.report_class_conf) == DEFAULT_LABEL_FLOORS


def test_textured_ego_motion_is_off_unless_asked():
    # the phone's ego_textured setting is off by default too (Settings.kt)
    import argparse

    from wazeomatic.build import add_scene_args, build_second_stage
    ap = argparse.ArgumentParser()
    add_scene_args(ap)
    for extra, textured in (([], False), (["--ego-textured"], True)):
        _, _, scene = build_second_stage(ap.parse_args(["--no-vehicle", "--no-weather"] + extra))
        assert scene.ego.textured is textured


def test_detector_threshold_never_above_the_report_floor():
    # the phone runs its detectors at Settings.effectiveDetConf = min(det_conf, conf); the desktop resolves
    # --conf and --report-conf the same way, so the same pair of settings drops the same boxes
    import eval_events

    def conf(parser, *argv):
        return DetectorSpec.from_args(parser.parse_args(list(argv))).conf

    rv = run_video.build_parser()
    assert conf(rv, "clip.mp4") == 0.35                                      # det_conf 0.35, conf 0.40
    assert conf(rv, "clip.mp4", "--report-conf", "0.2") == 0.2
    assert conf(rv, "clip.mp4", "--conf", "0.5", "--report-conf", "0.45") == 0.45
    assert conf(rv, "clip.mp4", "--conf", "0.1") == 0.1
    ev = eval_events.build_parser()
    assert conf(ev) == 0.25                                                  # the low metrics default stays
    assert conf(ev, "--report-conf", "0.2") == 0.2
    # a tool without a report floor keeps --conf as given
    from argparse import ArgumentParser

    from wazeomatic.build import add_detector_args, detector_conf
    bare = ArgumentParser()
    add_detector_args(bare)
    assert conf(bare, "--conf", "0.6") == 0.6
    assert detector_conf(0.35, 0.40) == 0.35 and detector_conf(0.35, None) == 0.35


def test_phone_fusion_overlap_matches_the_desktop():
    # EnsembleDetector fuses with --fusion-iou for wbf and nms alike; the phone's fusion_iou is its twin
    import re

    kt = (ROOT / "android" / "detector" / "app" / "src" / "main" / "java" / "com" / "wazeomatic" / "detector"
          / "Settings.kt").read_text(encoding="utf-8")
    phone = float(re.search(r"val fusionIou: Float = ([0-9.]+)f", kt).group(1))
    assert phone == run_video.build_parser().parse_args(["clip.mp4"]).fusion_iou == DetectorSpec().fusion_iou
    assert '"fusion_iou"' in kt.split("KNOWN_KEYS", 1)[1].split(")", 1)[0]


def test_phone_waze_pin_settings_match_the_desktop():
    # the phone searches a Waze screenshot every waze_pins_s and --waze-pins is its twin; a pin holds back a report
    # only when asked, on both sides
    import re

    kt = (ROOT / "android" / "detector" / "app" / "src" / "main" / "java" / "com" / "wazeomatic" / "detector"
          / "Settings.kt").read_text(encoding="utf-8")
    pins_s = float(re.search(r"val wazePinsS: Float = ([0-9.]+)f", kt).group(1))
    skip = re.search(r"val wazePinSkip: Boolean = (true|false)", kt).group(1) == "true"
    args = run_video.build_parser().parse_args(["clip.mp4"])
    assert args.waze_pins == pins_s and pins_s >= 1.0
    assert args.waze_pin_skip is skip is ReportConfig().waze_pin_skip is False
    keys = kt.split("KNOWN_KEYS", 1)[1].split(")", 1)[0]
    assert '"waze_pins_s"' in keys and '"waze_pin_skip"' in keys


def test_waze_pin_interval_limits_match_the_phone():
    # the screenshot interval stays within 1..60 s on both sides (WazeVision.pinIntervalMs, pins_interval_s), and a
    # value that is not a finite number never reaches the loop: the phone keeps the value it had
    # (Settings.acceptedPinsS), the command line refuses it
    import re

    from wazeomatic import waze_vision

    kt = (ROOT / "android" / "detector" / "app" / "src" / "main" / "java" / "com" / "wazeomatic" / "detector"
          / "WazeVision.kt").read_text(encoding="utf-8")
    assert float(re.search(r"const val MIN_PINS_S = ([0-9.]+)f", kt).group(1)) == waze_vision.MIN_PINS_S == 1.0
    assert float(re.search(r"const val MAX_PINS_S = ([0-9.]+)f", kt).group(1)) == waze_vision.MAX_PINS_S == 60.0
    ap = run_video.build_parser()
    for bad in ("nan", "inf", "-inf", "x"):
        with pytest.raises(SystemExit):
            ap.parse_args(["clip.mp4", "--waze-pins=" + bad])
    assert ap.parse_args(["clip.mp4", "--waze-pins=120"]).waze_pins == 60.0
    assert ap.parse_args(["clip.mp4", "--waze-pins=-1"]).waze_pins == 0.0
    assert ap.parse_args(["clip.mp4", "--waze-pins=0.5"]).waze_pins == 0.5   # the loop waits at least 1 s


def test_label_floor_only_raises_the_bar():
    cfg = ReportConfig(min_confidence=0.6, min_confidence_by_label={"pothole": 0.45}, global_cooldown_s=0)
    rm = ReportManager(cfg, clock=lambda: 1000.0)
    d = Detection("pothole", 0.5, (0.5, 0.5, 0.1, 0.1))        # above the label floor, below min_confidence
    assert [e for i in range(4) for e in rm.update([d], frame_index=i)] == []


def test_adb_sink_is_dry_run_unless_asked():
    from wazeomatic.schema import HazardEvent
    ev = HazardEvent("HAZARD_ON_ROAD_POTHOLE", 0.9, source="sim")
    cmd = AdbBroadcastSink().command(ev)
    assert cmd[cmd.index("dry_run") + 1] == "true"
    (sink,) = build_sinks(["adb"])
    assert sink.dry_run is True
    args = run_video.build_parser().parse_args(["clip.mp4", "--sink", "adb"])
    assert args.adb_live is False
    live = AdbBroadcastSink(dry_run=False).command(ev)
    assert live[live.index("dry_run") + 1] == "false"


def test_missing_hazard_model_is_fatal(tmp_path):
    spec = DetectorSpec(hazard_models=[tmp_path / "nope.onnx"], coco_model=None)
    with pytest.raises(SystemExit) as e:
        build_hazard_detector(spec)
    assert "hazard model not found" in str(e.value)
    with pytest.raises(SystemExit):
        build_detectors(spec)
    # asking for no hazard model at all is still allowed
    assert build_hazard_detector(DetectorSpec(hazard_models=[], coco_model=None)) is None


class _Dying:
    """Three frames, then the decoder blows up."""
    effective_fps = 10.0

    def __iter__(self):
        for i in range(3):
            yield Frame(np.zeros((36, 64, 3), np.uint8), i, i / 10)
        raise RuntimeError("decoder exploded")


class _Finishing(_Dying):
    def __iter__(self):
        for i in range(3):
            yield Frame(np.zeros((36, 64, 3), np.uint8), i, i / 10)


def test_prefetch_passes_a_source_failure_on():
    seen = []
    with pytest.raises(SourceError):
        for fr in Prefetch(_Dying(), depth=2):
            seen.append(fr.index)
    assert seen == [0, 1, 2]
    assert [fr.index for fr in Prefetch(_Finishing(), depth=2)] == [0, 1, 2]


def test_pipeline_stats_tell_a_dead_source_from_a_finished_one():
    def run(src):
        pipe = Pipeline([], ReportManager(ReportConfig()), [], parallel=False)
        return pipe.run(src)

    ok = run(Prefetch(_Finishing(), depth=2))
    assert (ok.ended, ok.error, ok.frames) == ("completed", "", 3)
    bad = run(Prefetch(_Dying(), depth=2))
    assert bad.ended == "error" and "decoder exploded" in bad.error and bad.frames == 3
    assert bad.summary()["ended"] == "error"


def test_unknown_hazard_key_in_classes_yaml_is_dropped(tmp_path):
    from wazeomatic.schema import HAZARD_TYPES, load_class_to_hazard
    y = tmp_path / "classes.yaml"
    y.write_text("hazard_map:\n  pothole: HAZARD_ON_ROAD_POTHOLES\n  cone: HAZARD_ON_ROAD_CONSTRUCTION\n", encoding="utf-8")
    warnings = []
    m = load_class_to_hazard(y, warn=warnings.append)
    assert "pothole" not in m and m["cone"] == "HAZARD_ON_ROAD_CONSTRUCTION"
    assert len(warnings) == 1 and "HAZARD_ON_ROAD_POTHOLES" in warnings[0]
    assert all(v in HAZARD_TYPES for v in m.values())
    # the shipped file is clean
    shipped = load_class_to_hazard(ROOT / "configs" / "classes.yaml", warn=warnings.append)
    assert len(warnings) == 1 and shipped["worker"] == "HAZARD_ON_ROAD_CONSTRUCTION"


def test_datasets_root_resolution(monkeypatch, tmp_path):
    from wazeomatic import paths
    monkeypatch.setenv("WAZEOMATIC_DATASETS", str(tmp_path))
    assert paths.datasets_root() == tmp_path
    assert paths.merged_dataset() == tmp_path / "wazeomatic_hazards_v3"


def test_adb_sink_never_passes_an_empty_argument():
    from wazeomatic.schema import HAZARD_TYPES, HazardEvent
    for key in HAZARD_TYPES:                       # Police, Crash and plain Hazard have no subcategory
        cmd = AdbBroadcastSink().command(HazardEvent(key, 0.9, source="sim"))
        assert "" not in cmd, key
        assert cmd[cmd.index("hazard_type") + 1] == key
        assert cmd[-3:] == ["--es", "dry_run", "true"]


class _Strided:
    """Every 5th decoded frame of a clip, as VideoSource(step=5) hands them over."""
    effective_fps = 4.0

    def __iter__(self):
        for i in range(0, 40, 5):
            yield Frame(np.zeros((36, 64, 3), np.uint8), i, i / 20)


class _ConeEveryFrame:
    last_ms = 0.0

    def __call__(self, _image):
        return [Detection("cone", 0.9, (0.5, 0.5, 0.05, 0.08))]


def test_persistence_window_counts_inference_frames_not_decoded_ones():
    # with step 5 the decoded index jumps by 5; a window of 10 decoded frames held two inference frames and
    # a cone seen in every one of them never reached min_hits 3 (the app counts inference frames)
    events = []

    class Sink:
        def send(self, ev):
            events.append(ev)

        def close(self):
            pass

    pipe = Pipeline([_ConeEveryFrame()], ReportManager(ReportConfig(global_cooldown_s=0.0)), [Sink()], parallel=False)
    pipe.run(_Strided())
    assert [e.hazard_type for e in events] == ["HAZARD_ON_ROAD_CONSTRUCTION"]

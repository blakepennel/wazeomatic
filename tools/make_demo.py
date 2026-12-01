"""Build the demo GIF (docs/images/demo_us.gif, kept out of git for now) from the segment list in configs/demo_segments.csv.

    python tools/make_demo.py --clips F:/dev/datasets/demo_us
    python tools/make_demo.py --clips F:/dev/datasets/demo_us --reuse      # GIF only, from the last pipeline runs

Each row of the segment list names a clip (a path under --clips), the span of the clip to show, the seconds of
warm-up the pipeline runs before the span, the opt-in flags (only the ones in OPT_IN_FLAGS; every other setting is
the default) and the clip's author, licence and source page. For each row the script runs ``python -m
wazeomatic.run_video <clip> --start <start - warmup> --max-frames <n> --record ... --sink jsonl:...`` from the repo
root with --record-clean, so the boxes are the ones run_video.py draws (only those that counted toward a report), then cuts the
span out of the recorded video, crops off the rows the row names (burned-in timestamp, GPS or speed strips; the
crop is applied to the recorded picture only, after the pipeline has seen the whole frame), scales it to the GIF
width and adds a label bar: the hazard and what the pipeline has done so far (credits go in the README caption and
NOTICE.md, written from the summary, not over the picture). The frame on which a
report goes out is held for --hold seconds, and the label bar says so.

A row whose span holds no report of its ``expect`` type stops the script: the GIF only shows reports the pipeline
made. Other reports inside the span are printed and written to the summary, so the README caption can name them.
The GIF is written with ffmpeg (palettegen + paletteuse, loops forever); the script fails if it is over --max-mb.
Clips: assets/videos/README.md says where each one comes from.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# run_video.py flags a row may add: rules that ship off by default. Thresholds, floors, crops and model choices
# are not in this list on purpose: a demo runs the shipped settings.
OPT_IN_FLAGS = frozenset({"--shoulder-cars", "--stopped-vehicle"})

COLUMNS = ("hazard", "clip", "start", "end", "warmup", "flags", "crop_top", "crop_bottom", "expect",
           "author", "licence", "source", "page", "url")

# licences whose footage may go into the repo as a short excerpt (NOTICE.md)
ALLOWED_LICENCE_PREFIXES = ("CC0", "Public domain", "CC BY ", "CC BY-SA ")


@dataclass
class Segment:
    hazard: str
    clip: str
    start: float
    end: float
    warmup: float
    flags: list[str] = field(default_factory=list)
    crop_top: float = 0.0
    crop_bottom: float = 0.0
    expect: str = ""
    author: str = ""
    licence: str = ""
    source: str = ""
    page: str = ""
    url: str = ""

    @property
    def run_start(self) -> float:
        """Where the pipeline starts: the warm-up before the span, never before the clip's first frame."""
        return max(0.0, self.start - self.warmup)

    @property
    def share_alike(self) -> bool:
        return self.licence.startswith("CC BY-SA")


def parse_segments(text: str) -> list[Segment]:
    """The segments of a segment list (CSV with a header row; lines starting with # are comments)."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"segment list lacks columns: {', '.join(missing)}")
    out = []
    for n, row in enumerate(reader, start=1):
        row = {k: (v or "").strip() for k, v in row.items() if k}
        try:
            seg = Segment(hazard=row["hazard"], clip=row["clip"], start=float(row["start"]), end=float(row["end"]),
                          warmup=float(row["warmup"] or 0), flags=row["flags"].split(),
                          crop_top=float(row["crop_top"] or 0), crop_bottom=float(row["crop_bottom"] or 0),
                          expect=row["expect"], author=row["author"], licence=row["licence"],
                          source=row["source"], page=row["page"], url=row["url"])
        except ValueError as e:
            raise ValueError(f"segment {n}: {e}") from None
        check_segment(seg, n)
        out.append(seg)
    return out


def check_segment(seg: Segment, n: int = 0) -> None:
    where = f"segment {n} ({seg.hazard or '?'})"
    if not seg.hazard or not seg.clip or not seg.expect:
        raise ValueError(f"{where}: hazard, clip and expect are required")
    if not (0 <= seg.start < seg.end):
        raise ValueError(f"{where}: span {seg.start}-{seg.end} is empty")
    if seg.warmup < 0:
        raise ValueError(f"{where}: negative warm-up")
    if not (0 <= seg.crop_top < 0.5 and 0 <= seg.crop_bottom < 0.5):
        raise ValueError(f"{where}: crop_top and crop_bottom are fractions below 0.5")
    bad = [f for f in seg.flags if f not in OPT_IN_FLAGS]
    if bad:
        raise ValueError(f"{where}: {' '.join(bad)} is not an opt-in rule flag; a demo runs the default settings")
    if not seg.author or not seg.page or not seg.source:
        raise ValueError(f"{where}: author, source and page are required")
    if not seg.licence.startswith(ALLOWED_LICENCE_PREFIXES):
        raise ValueError(f"{where}: licence {seg.licence!r} is not CC0, public domain, CC BY or CC BY-SA")


def credit_text(seg: Segment) -> str:
    """The credit of a segment in the run summary (for the README caption and NOTICE.md), e.g. "Police - Jane Doe, CC BY-SA 4.0, Wikimedia Commons"."""
    text = f"{seg.hazard} - {seg.author}, {seg.licence}, {seg.source}"
    if seg.flags:
        text += f" ({' '.join(seg.flags)} on)"
    return text


def gif_licence(segments: list[Segment]) -> str:
    """The licence the finished GIF carries: the share-alike licence of its clips as soon as one is share-alike
    (the newest version among them), else the newest CC BY among them, else CC0 / public domain."""
    def newest(lics: list[str]) -> str:
        return max(lics, key=lambda lic: [int(x) for x in lic.split()[-1].split(".") if x.isdigit()] or [0])

    sa = [s.licence.split(" (")[0] for s in segments if s.share_alike]
    if sa:
        return newest(sa)
    by = [s.licence.split(" (")[0] for s in segments if s.licence.startswith("CC BY ")]
    return newest(by) if by else "CC0 / public domain"


def max_frames(seg: Segment, fps: float, step: int) -> int:
    """Inference frames run_video needs to reach the end of the span from run_start."""
    return int(math.ceil((seg.end - seg.run_start) * fps / step)) + 2


def processed_times(first_index: int, fps: float, step: int, n: int) -> list[float]:
    """Clip times of the frames run_video's VideoSource yields after a seek that lands on ``first_index``:
    every frame whose index is a multiple of ``step``."""
    i0 = int(math.ceil(first_index / step)) * step
    return [(i0 + k * step) / fps for k in range(n)]


def gif_frame_plan(times: list[float], start: float, end: float, gif_fps: float,
                   report_frames: set[int], hold_s: float) -> list[tuple[int, bool]]:
    """(recorded frame, held) per GIF frame: the newest recorded frame at each GIF tick of the span, with the
    first tick that shows a report frame repeated for ``hold_s`` seconds."""
    plan: list[tuple[int, bool]] = []
    shown: set[int] = set()
    k = -1
    for j in range(int(round((end - start) * gif_fps))):
        t = start + j / gif_fps
        while k + 1 < len(times) and times[k + 1] <= t + 1e-6:
            k += 1
        if k < 0:
            continue
        # a report frame that falls between two ticks (recorded faster than the GIF runs) is shown all the same
        hit = [r for r in report_frames if r <= k and r not in shown]
        if hit:
            shown.update(hit)
            r = max(hit)
            plan.append((r, False))
            plan += [(r, True)] * int(round(hold_s * gif_fps))
        else:
            plan.append((k, False))
    return plan


def waze_name(ev: dict) -> str:
    sub = ev.get("waze_subcategory") or ""
    cat = ev.get("waze_category") or ev.get("hazard_type", "")
    if sub:
        return f"{cat} > {sub}"
    # a report Waze files without a subcategory (animals): name what was seen
    return f"{cat} ({ev['label'].replace('_', ' ')})" if ev.get("label") else cat


# ---------------------------------------------------------------------------------------------------------------
# the parts that run the pipeline and write pictures


def first_frame_index(path: Path, start_s: float) -> tuple[int, float]:
    """The frame index a seek to ``start_s`` lands on, as VideoSource seeks, and the clip's frame rate."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
    cap.release()
    return idx, fps


def run_pipeline(seg: Segment, clip: Path, work: Path, step: int, reuse: bool) -> dict:
    """Run run_video.py over the warm-up and the span; returns the paths and the events it sent."""
    work.mkdir(parents=True, exist_ok=True)
    rec, events, stats, log = (work / "run.mp4", work / "events.jsonl", work / "stats.json", work / "run.log")
    idx0, fps = first_frame_index(clip, seg.run_start)
    n = max_frames(seg, fps, step)
    if not (reuse and rec.exists() and stats.exists()):
        for p in (rec, events, stats):
            p.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "wazeomatic.run_video", str(clip), "--start", f"{seg.run_start:g}",
               "--max-frames", str(n), "--record", str(rec), "--sink", f"jsonl:{events}",
               "--stats-json", str(stats), "--record-clean", *seg.flags]
        if step != 3:
            cmd += ["--step", str(step)]
        print("[run] " + " ".join(cmd), file=sys.stderr)
        with log.open("w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n")
            f.flush()
            res = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if res.returncode != 0:
            raise SystemExit(f"run_video failed for {seg.hazard} (exit {res.returncode}); see {log}")
    evs = [json.loads(ln) for ln in events.read_text(encoding="utf-8").splitlines() if ln.strip()] \
        if events.exists() else []
    return {"record": rec, "events": evs, "first_index": idx0, "fps": fps, "frames": n}


def fit_frame(img, width: int):
    """The picture scaled to ``width`` and brought to 16:9, so clips of other shapes (4:3 phones) can follow each
    other in one GIF: a taller picture loses equal strips at top and bottom, a wider one gets black bars."""
    import cv2
    import numpy as np

    img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
    target = int(round(width * 9 / 16))
    h = img.shape[0]
    if h > target:
        top = (h - target) // 2
        return img[top: top + target]
    if h < target:
        pad = np.zeros((target - h, width, 3), img.dtype)
        return np.vstack([pad[: (target - h) // 2], img, pad[(target - h) // 2:]])
    return img


def label_bar(width: int, text: str, report: bool):
    """One line under the picture: the hazard and what the pipeline has done so far. No credit: credits are in the
    README caption and NOTICE.md, where they do not cover the picture."""
    import cv2
    import numpy as np

    bar = np.full((34, width, 3), 24, np.uint8)
    s = 0.62
    while s > 0.35 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0][0] > width - 16:
        s -= 0.02
    cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, s, (90, 200, 255) if report else (235, 235, 235), 1,
                cv2.LINE_AA)
    return bar


def segment_frames(seg: Segment, number: int, total: int, run: dict, step: int, gif_fps: float, width: int,
                   hold_s: float, out_dir: Path, counter: int) -> tuple[int, dict]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(run["record"]))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    times = processed_times(run["first_index"], run["fps"], step, len(frames))
    in_span = [(k, ev) for ev in run["events"] for k in [int(ev["frame_index"]) - 1]
               if 0 <= k < len(times) and seg.start <= times[k] < seg.end]
    wanted = [(k, ev) for k, ev in in_span if ev.get("hazard_type") == seg.expect]
    if not wanted:
        seen = ", ".join(f"{ev.get('hazard_type')} at {times[int(ev['frame_index']) - 1]:.1f} s"
                         for ev in run["events"] if 0 <= int(ev["frame_index"]) - 1 < len(times)) or "none"
        raise SystemExit(f"{seg.hazard}: no {seg.expect} report in {seg.start:g}-{seg.end:g} s (reports: {seen})")
    report_frames = {k for k, _ in in_span}
    first_k, first_ev = min(wanted, key=lambda kv: kv[0])
    plan = gif_frame_plan(times, seg.start, seg.end, gif_fps, report_frames, hold_s)
    credit = credit_text(seg)
    for k, held in plan:
        img = frames[k]
        h = img.shape[0]
        img = img[int(seg.crop_top * h): h - int(seg.crop_bottom * h)]
        img = fit_frame(img, width)
        done = [ev for kk, ev in in_span if kk <= k]
        if done:
            ev = done[-1]
            line1 = f"{number}/{total}  {seg.hazard}:  reported {waze_name(ev)}"
            if held:
                line1 += "  (paused)"
        else:
            line1 = f"{number}/{total}  {seg.hazard}:  watching"
        img = np.vstack([img, label_bar(width, line1, bool(done))])
        counter += 1
        cv2.imwrite(str(out_dir / f"{counter:05d}.png"), img)
    info = {"hazard": seg.hazard, "clip": seg.clip, "span": [seg.start, seg.end], "run_start": seg.run_start,
            "flags": seg.flags, "credit": credit,
            "reports_in_span": [{"t": round(times[k], 2), "hazard_type": ev.get("hazard_type"),
                                 "label": ev.get("label"), "confidence": round(ev["confidence"], 3),
                                 "expected": ev.get("hazard_type") == seg.expect} for k, ev in in_span],
            "reports_outside_span": [{"t": round(times[int(ev["frame_index"]) - 1], 2),
                                      "hazard_type": ev.get("hazard_type"), "label": ev.get("label")}
                                     for ev in run["events"]
                                     if (int(ev["frame_index"]) - 1, ev) not in in_span
                                     and 0 <= int(ev["frame_index"]) - 1 < len(times)],
            "first_report_t": round(times[first_k], 2), "first_report": waze_name(first_ev)}
    return counter, info


DENOISE = "hqdn3d=3:3:6:6"


def write_gif(frames_dir: Path, out: Path, gif_fps: float, colours: int) -> None:
    """One palette for the whole GIF (light denoise first: dashcam noise costs more bytes than detail), ordered
    dither, only the changed rectangle per frame, loops forever."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is needed on PATH to write the GIF")
    out.parent.mkdir(parents=True, exist_ok=True)
    palette = frames_dir.parent / "palette.png"
    src = ["-framerate", f"{gif_fps:g}", "-i", str(frames_dir / "%05d.png")]
    subprocess.run([ffmpeg, "-v", "error", "-y", *src, "-vf",
                    f"{DENOISE},palettegen=max_colors={colours}:stats_mode=diff", str(palette)], check=True)
    subprocess.run([ffmpeg, "-v", "error", "-y", *src, "-i", str(palette), "-lavfi",
                    f"[0:v]{DENOISE}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", default=str(ROOT / "configs" / "demo_segments.csv"))
    ap.add_argument("--clips", default=str(ROOT / "assets" / "videos" / "demo_us"),
                    help="folder the segment list's clip paths are relative to")
    ap.add_argument("--work", default=str(ROOT / "runs" / "demo_us"), help="pipeline runs and GIF frames")
    ap.add_argument("--out", default=str(ROOT / "docs" / "images" / "demo_us.gif"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--gif-fps", type=float, default=8.0)
    ap.add_argument("--colours", type=int, default=128, help="palette size; lowered step by step to 32 while the GIF is over --max-mb")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds the first report frame is held")
    ap.add_argument("--max-mb", type=float, default=8.0)
    ap.add_argument("--reuse", action="store_true", help="reuse earlier pipeline runs in --work")
    ap.add_argument("--keep-going", action="store_true",
                    help="leave a segment without its report out of the GIF instead of stopping")
    args = ap.parse_args(argv)

    step = 3     # run_video.py's default
    segments = parse_segments(Path(args.segments).read_text(encoding="utf-8"))
    work = Path(args.work)
    frames_dir = work / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    counter, summary = 0, []
    for n, seg in enumerate(segments, start=1):
        clip = Path(args.clips) / seg.clip
        if not clip.exists():
            raise SystemExit(f"{seg.hazard}: clip not found: {clip} (assets/videos/README.md)")
        run = run_pipeline(seg, clip, work / f"{n:02d}_{seg.hazard.lower().replace(' ', '_')}", step, args.reuse)
        try:
            counter, info = segment_frames(seg, n, len(segments), run, step, args.gif_fps, args.width, args.hold,
                                           frames_dir, counter)
        except SystemExit as e:
            if not args.keep_going:
                raise
            print(f"[segment {n}] left out: {e}", file=sys.stderr)
            continue
        summary.append(info)
        print(f"[segment {n}] {seg.hazard}: report at {info['first_report_t']:.1f} s ({info['first_report']}); "
              f"in span {json.dumps(info['reports_in_span'])}", file=sys.stderr)
    out = Path(args.out)
    colours = args.colours
    while True:
        write_gif(frames_dir, out, args.gif_fps, colours)
        mb = out.stat().st_size / 1e6
        if mb <= args.max_mb or colours <= 32:
            break
        colours = max(32, colours * 3 // 4)
        print(f"[gif] {mb:.2f} MB, again with {colours} colours", file=sys.stderr)
    (work / "summary.json").write_text(json.dumps({"gif": str(out), "mb": round(mb, 2), "frames": counter,
                                                   "colours": colours, "licence": gif_licence(segments),
                                                   "segments": summary},
                                                  indent=2), encoding="utf-8")
    print(f"[gif] {out}: {counter} frames, {mb:.2f} MB, licence {gif_licence(segments)}", file=sys.stderr)
    if mb > args.max_mb:
        print(f"[error] the GIF is over {args.max_mb} MB", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

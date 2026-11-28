"""Frame sources: video files, webcams, and a camera-style degradation filter.

The simulator feeds recorded dashcam video through the exact code path the phone
uses. ``CameraSim`` makes clean footage look like a phone camera on a dash mount:
lower resolution, mild blur, JPEG blocking and exposure drift.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray      # BGR uint8
    index: int             # index in the source (decoded frame number)
    ts: float              # seconds since source start (a looping video keeps counting)


@dataclass
class CameraSim:
    """Cheap approximation of a phone camera at 720p on a windshield mount."""

    width: int = 1280
    height: int = 720
    blur_sigma: float = 0.8
    jpeg_quality: int = 70
    exposure_jitter: float = 0.12     # +-fraction of brightness drift
    noise_sigma: float = 2.0
    seed: Optional[int] = 0

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._gain = 1.0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if img.shape[1] != self.width or img.shape[0] != self.height:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if self.blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_sigma)
        # slow random-walk exposure drift, like auto-exposure hunting
        self._gain += self._rng.uniform(-0.02, 0.02)
        lo, hi = 1 - self.exposure_jitter, 1 + self.exposure_jitter
        self._gain = min(max(self._gain, lo), hi)
        out = img.astype(np.float32) * self._gain
        if self.noise_sigma > 0:
            out += np.random.default_rng(self._rng.randrange(1 << 30)).normal(0, self.noise_sigma, out.shape)
        img = np.clip(out, 0, 255).astype(np.uint8)
        if self.jpeg_quality < 100:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img


class SourceError(RuntimeError):
    """The frame source stopped for a reason other than reaching its end."""


class VideoSource:
    """Iterate frames of a video file at a fixed step (every ``step``-th frame).

    ``time_scale`` divides the timestamps: with ``step`` 10 on a 20 fps clip and ``time_scale`` 3, frames come
    every 0.5 s of the clip but are stamped 1/6 s apart, so a static scene looks as it would from a car driving
    three times as fast, seen at 6 frames a second (tools/eval_vehicle.py --speedup)."""

    def __init__(self, path: str | Path, step: int = 1, loop: bool = False,
                 start_s: float = 0.0, max_frames: Optional[int] = None,
                 sim: Optional[CameraSim] = None, time_scale: float = 1.0):
        self.path = str(path)
        self.step = max(1, step)
        self.loop = loop
        self.start_s = start_s
        self.max_frames = max_frames
        self.sim = sim
        self.time_scale = time_scale
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def effective_fps(self) -> float:
        return self.fps / self.step

    def __iter__(self) -> Iterator[Frame]:
        emitted = 0
        # with loop, the frames of the passes already played: time keeps running across loops (the phone's
        # VideoSource loopOffsetUs), so the time-gated rules and the scene windows never see it jump back
        offset = 0
        end: Optional[int] = None
        while True:
            if self.start_s:
                self.cap.set(cv2.CAP_PROP_POS_MSEC, self.start_s * 1000.0)
            idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
            if end is not None:
                if end <= idx:
                    return          # the last pass gave no frame (empty or unreadable clip): do not spin
                offset += end - idx  # the first frame of this pass comes one frame after the last one
            while True:
                ok = self.cap.grab()
                if not ok:
                    self._check_complete(idx)
                    break
                if idx % self.step == 0:
                    ok, img = self.cap.retrieve()
                    if not ok:
                        self._check_complete(idx)
                        break
                    if self.sim is not None:
                        img = self.sim(img)
                    yield Frame(img, idx, (offset + idx) / self.fps / self.time_scale)
                    emitted += 1
                    if self.max_frames and emitted >= self.max_frames:
                        return
                idx += 1
            if not self.loop:
                return
            end = idx
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _check_complete(self, idx: int) -> None:
        """A decoder that gives up well before the container's frame count hit a corrupt or
        truncated file. Containers are often a few frames off, so allow a small margin."""
        if self.frame_count and idx < self.frame_count - max(5, int(0.02 * self.frame_count)):
            raise SourceError(f"{self.path}: decoding stopped at frame {idx} of {self.frame_count}")

    def release(self) -> None:
        self.cap.release()


def camera_device(spec: int | str) -> int | str:
    """A camera index (0, "0") as an int; a device path ("/dev/video0") or URL stays a string."""
    if isinstance(spec, str) and spec.strip().isdigit():
        return int(spec)
    return spec


class CameraSource:
    """Webcam / capture device through OpenCV: an index (desktop webcam) or a V4L2 device path such as
    /dev/video0 (a USB camera on the Raspberry Pi; opened with the V4L2 backend).

    ``fourcc`` "MJPG" asks a USB camera for compressed frames, which most need for 720p at 30 fps over USB 2;
    ``fps`` 0 keeps the device's rate; ``buffer_size`` 1 keeps the driver from queueing stale frames where the
    backend supports it (V4L2 does)."""

    def __init__(self, index: int | str = 0, width: int = 1280, height: int = 720, step: int = 1,
                 sim: Optional[CameraSim] = None, max_frames: Optional[int] = None,
                 max_read_failures: int = 50, fps: float = 0.0, fourcc: str = "", buffer_size: int = 1,
                 backend: Optional[int] = None):
        dev = camera_device(index)
        if backend is None and isinstance(dev, str) and dev.startswith("/dev/video"):
            backend = cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(dev, backend) if backend is not None else cv2.VideoCapture(dev)
        self.max_frames = max_frames
        self.index = dev
        self.max_read_failures = max_read_failures
        if not self.cap.isOpened():
            raise SourceError(f"cannot open camera {dev}")
        # the pixel format first: V4L2 picks the sizes it offers from it
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4].ljust(4)))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if buffer_size:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
        self.step = max(1, step)
        self.sim = sim
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        # what the device agreed to, which can differ from what was asked
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)

    @property
    def effective_fps(self) -> float:
        return self.fps / self.step

    def __iter__(self) -> Iterator[Frame]:
        import time

        t0 = time.time()
        idx = 0
        emitted = 0
        misses = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                # a camera has no end of stream: one dropped frame is normal (USB hiccup, virtual
                # camera restart), a long run of them means the device is gone
                misses += 1
                if misses > self.max_read_failures:
                    raise SourceError(f"camera {self.index} delivered no frame {misses} times in a row "
                                      f"after {idx} frames")
                time.sleep(0.02)
                continue
            misses = 0
            if idx % self.step == 0:
                if self.sim is not None:
                    img = self.sim(img)
                yield Frame(img, idx, time.time() - t0)
                emitted += 1
                if self.max_frames and emitted >= self.max_frames:
                    return
            idx += 1

    def release(self) -> None:
        self.cap.release()


PICAMERA2_HELP = ("on Raspberry Pi OS install it with 'sudo apt install python3-picamera2' and create the venv "
                  "with --system-site-packages (docs/raspberry-pi.md)")


class PiCameraSource:
    """The Raspberry Pi camera module (CSI ribbon) through picamera2 / libcamera.

    picamera2 is imported here, not at module import, so everything else runs without it. Frames come as
    "RGB888", which picamera2 lays out B, G, R: the BGR order OpenCV and the detectors expect. A 4-channel
    array (XRGB8888) loses its fourth channel. ``fps`` 0 keeps the sensor mode's rate.
    """

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 0.0, step: int = 1,
                 sim: Optional[CameraSim] = None, max_frames: Optional[int] = None, camera_num: int = 0,
                 max_read_failures: int = 50):
        try:
            from picamera2 import Picamera2
        except ImportError as e:
            raise SourceError(f"picamera2 is not installed: {PICAMERA2_HELP}") from e
        try:
            self.cam = Picamera2(camera_num)
        except Exception as e:  # noqa: BLE001 - IndexError / RuntimeError when libcamera sees no camera
            raise SourceError(f"no Pi camera {camera_num}: {e} (ribbon cable, 'rpicam-hello --list-cameras')") from e
        controls = {"FrameRate": float(fps)} if fps else {}
        config = self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"},
                                                     controls=controls)
        self.cam.configure(config)
        self.cam.start()
        self.width, self.height = width, height
        self.fps = float(fps) if fps else 30.0
        self.step = max(1, step)
        self.sim = sim
        self.max_frames = max_frames
        self.camera_num = camera_num
        self.max_read_failures = max_read_failures
        self._closed = False

    @property
    def effective_fps(self) -> float:
        return self.fps / self.step

    def __iter__(self) -> Iterator[Frame]:
        import time

        t0 = time.time()
        idx = emitted = misses = 0
        while True:
            try:
                img = self.cam.capture_array("main")
            except Exception as e:  # noqa: BLE001 - counted like a failed cv2 read
                misses += 1
                if misses > self.max_read_failures:
                    raise SourceError(f"Pi camera {self.camera_num} failed {misses} times in a row after "
                                      f"{idx} frames: {e}") from e
                time.sleep(0.02)
                continue
            misses = 0
            if idx % self.step == 0:
                if img.ndim == 3 and img.shape[2] == 4:
                    img = img[:, :, :3]
                img = np.ascontiguousarray(img)
                if self.sim is not None:
                    img = self.sim(img)
                yield Frame(img, idx, time.time() - t0)
                emitted += 1
                if self.max_frames and emitted >= self.max_frames:
                    return
            idx += 1

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.cam.stop()
        finally:
            self.cam.close()


class Prefetch:
    """Decodes (and degrades, with CameraSim) frames on a background thread so the inference
    thread never waits on disk or the camera. ``depth`` frames are buffered; for a live camera
    keep it at 1-2 so the pipeline does not fall behind real time.

    ``latest``: when the buffer is full, the oldest frame is dropped instead of the reader waiting, so the
    pipeline always gets the newest frame of a live camera however slow inference is (``dropped`` counts them).
    Never for a video file, whose frames would be skipped.
    """

    def __init__(self, source, depth: int = 2, latest: bool = False):
        import queue
        import threading

        self.source = source
        self.depth = max(1, depth)
        self.latest = latest
        self.dropped = 0
        self._q: "queue.Queue" = queue.Queue(maxsize=self.depth)
        self._stop = threading.Event()
        self._done = object()
        self._thread = threading.Thread(target=self._run, name="prefetch", daemon=True)
        self._started = False
        self._error: Optional[BaseException] = None

    def __getattr__(self, name):  # width, height, fps, effective_fps, frame_count ...
        return getattr(self.source, name)

    def _put_latest(self, fr: Frame) -> None:
        import queue

        while True:
            try:
                self._q.put_nowait(fr)
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass        # the consumer took it meanwhile; try again

    def _run(self) -> None:
        try:
            for fr in self.source:
                if self._stop.is_set():
                    break
                if self.latest:
                    self._put_latest(fr)
                else:
                    self._q.put(fr)
        except BaseException as e:  # noqa: BLE001 - handed to the consumer, which re-raises it
            self._error = e
        finally:
            self._q.put(self._done)

    def __iter__(self) -> Iterator[Frame]:
        if not self._started:
            self._started = True
            self._thread.start()
        while True:
            item = self._q.get()
            if item is self._done:
                if self._error is not None:
                    # the source died on the background thread; ending the iteration quietly
                    # would make a broken run look like a finished one
                    raise SourceError(f"frame source failed: {self._error!r}") from self._error
                return
            yield item

    def release(self) -> None:
        self._stop.set()
        # unblock the producer if it is waiting on a full queue
        try:
            while True:
                self._q.get_nowait()
        except Exception:
            pass
        if self._started:
            self._thread.join(timeout=2.0)
        self.source.release()

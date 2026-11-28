"""Camera sources with fakes in place of the devices: picamera2 and cv2.VideoCapture."""
import sys
import time
import types

import cv2
import numpy as np
import pytest

from wazeomatic import run_video, sources
from wazeomatic.sources import CameraSource, Frame, PiCameraSource, Prefetch, SourceError, camera_device


# ---------------------------------------------------------------- Pi camera module (picamera2)

class FakePicamera2:
    instances: list = []
    fail_open = False

    def __init__(self, camera_num=0):
        if FakePicamera2.fail_open:
            raise IndexError("list index out of range")
        self.camera_num = camera_num
        self.config = None
        self.started = self.stopped = self.closed = False
        self.frames: list = []          # arrays, or exceptions to raise
        self.calls = 0
        FakePicamera2.instances.append(self)

    def create_video_configuration(self, main=None, controls=None, **kw):
        return {"main": main, "controls": controls, **kw}

    def configure(self, config):
        self.config = config

    def start(self):
        self.started = True

    def capture_array(self, name="main"):
        assert name == "main" and self.started
        self.calls += 1
        item = self.frames.pop(0) if self.frames else np.zeros((4, 6, 3), np.uint8)
        if isinstance(item, Exception):
            raise item
        return item

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


@pytest.fixture
def picamera2(monkeypatch):
    FakePicamera2.instances = []
    FakePicamera2.fail_open = False
    mod = types.ModuleType("picamera2")
    mod.Picamera2 = FakePicamera2
    monkeypatch.setitem(sys.modules, "picamera2", mod)
    return FakePicamera2


def bgr_frame(h=4, w=6, channels=3):
    img = np.zeros((h, w, channels), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 10, 20, 30       # picamera2 RGB888 is laid out B, G, R
    if channels == 4:
        img[..., 3] = 255
    return img


def test_pi_camera_asks_for_bgr_frames_at_the_size_and_rate(picamera2):
    src = PiCameraSource(width=1280, height=720, fps=15, max_frames=2)
    cam = picamera2.instances[0]
    assert cam.config["main"] == {"size": (1280, 720), "format": "RGB888"}
    assert cam.config["controls"] == {"FrameRate": 15.0}
    assert cam.started and (src.width, src.height, src.fps) == (1280, 720, 15.0)
    cam.frames = [bgr_frame(), bgr_frame()]
    frames = list(src)
    assert [f.index for f in frames] == [0, 1]
    assert frames[0].image.shape == (4, 6, 3) and tuple(frames[0].image[0, 0]) == (10, 20, 30)
    src.release()
    src.release()                                           # twice is fine
    assert cam.stopped and cam.closed


def test_pi_camera_without_a_rate_keeps_the_sensor_default(picamera2):
    PiCameraSource()
    assert picamera2.instances[0].config["controls"] == {}


def test_pi_camera_drops_the_fourth_channel(picamera2):
    src = PiCameraSource(max_frames=1)
    picamera2.instances[0].frames = [bgr_frame(channels=4)]
    (f,) = list(src)
    assert f.image.shape == (4, 6, 3) and f.image.flags["C_CONTIGUOUS"]
    assert tuple(f.image[0, 0]) == (10, 20, 30)


def test_pi_camera_step_and_max_frames(picamera2):
    src = PiCameraSource(step=3, max_frames=3)
    assert src.effective_fps == 10.0
    assert [f.index for f in src] == [0, 3, 6]
    assert picamera2.instances[0].calls == 7


def test_pi_camera_rides_out_a_failed_capture_but_not_a_dead_camera(picamera2):
    src = PiCameraSource(max_frames=2, max_read_failures=3)
    picamera2.instances[0].frames = [RuntimeError("timeout"), bgr_frame(), bgr_frame()]
    assert len(list(src)) == 2
    dead = PiCameraSource(max_read_failures=3)
    picamera2.instances[1].frames = [RuntimeError("camera gone")] * 10
    with pytest.raises(SourceError, match="failed 4 times"):
        list(dead)


def test_pi_camera_missing_picamera2_names_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "picamera2", None)     # import picamera2 -> ImportError
    with pytest.raises(SourceError, match="python3-picamera2"):
        PiCameraSource()


def test_pi_camera_not_found(picamera2):
    picamera2.fail_open = True
    with pytest.raises(SourceError, match="no Pi camera 0"):
        PiCameraSource()


def test_sources_module_does_not_import_picamera2():
    assert "picamera2" not in sources.__dict__


# ---------------------------------------------------------------- OpenCV cameras (webcam, USB on V4L2)

class FakeCapture:
    opened = []

    def __init__(self, dev, backend=None):
        self.dev, self.backend = dev, backend
        self.props: dict = {}
        self.sets: list = []
        self.reads: list = []
        self.released = False
        FakeCapture.opened.append(self)

    def isOpened(self):
        return self.dev != "/dev/video9"

    def set(self, prop, value):
        self.sets.append(prop)
        self.props[prop] = value
        return True

    def get(self, prop):
        return self.props.get(prop, 0)

    def read(self):
        item = self.reads.pop(0) if self.reads else (True, np.zeros((2, 2, 3), np.uint8))
        return item

    def release(self):
        self.released = True


@pytest.fixture
def capture(monkeypatch):
    FakeCapture.opened = []
    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def test_camera_device_specs():
    assert camera_device(0) == 0
    assert camera_device("1") == 1
    assert camera_device("/dev/video0") == "/dev/video0"
    assert camera_device("rtsp://cam/stream") == "rtsp://cam/stream"


def test_webcam_index_opens_with_the_default_backend(capture):
    src = CameraSource("0", width=640, height=480)
    cap = capture.opened[0]
    assert cap.dev == 0 and cap.backend is None
    assert (src.width, src.height) == (640, 480)
    assert cap.props[cv2.CAP_PROP_BUFFERSIZE] == 1
    assert cv2.CAP_PROP_FOURCC not in cap.props and cv2.CAP_PROP_FPS not in cap.props


def test_usb_camera_path_opens_with_v4l2_and_mjpg_first(capture):
    src = CameraSource("/dev/video0", width=1280, height=720, fps=30, fourcc="MJPG")
    cap = capture.opened[0]
    assert cap.dev == "/dev/video0" and cap.backend == cv2.CAP_V4L2
    assert cap.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert cap.sets.index(cv2.CAP_PROP_FOURCC) < cap.sets.index(cv2.CAP_PROP_FRAME_WIDTH)
    assert cap.props[cv2.CAP_PROP_FPS] == 30
    assert src.fps == 30 and src.index == "/dev/video0"


def test_camera_that_does_not_open(capture):
    with pytest.raises(SourceError, match="/dev/video9"):
        CameraSource("/dev/video9")


def test_camera_rides_out_dropped_frames_but_not_a_dead_device(capture):
    src = CameraSource(0, max_frames=2, max_read_failures=3)
    capture.opened[0].reads = [(False, None), (True, np.zeros((2, 2, 3), np.uint8))]
    assert len(list(src)) == 2
    dead = CameraSource(0, max_read_failures=3)
    capture.opened[1].reads = [(False, None)] * 10
    with pytest.raises(SourceError, match="no frame 4 times"):
        list(dead)


# ---------------------------------------------------------------- video files, looped

class FakeVideo:
    """cv2.VideoCapture over ``n`` numbered frames at ``fps``: grab / retrieve and the position properties."""

    def __init__(self, path, n=10, fps=10.0):
        self.n, self.fps, self.pos = n, fps, 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: self.n, cv2.CAP_PROP_FRAME_WIDTH: 4,
                cv2.CAP_PROP_FRAME_HEIGHT: 2, cv2.CAP_PROP_POS_FRAMES: self.pos}.get(prop, 0)

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.pos = int(value)
        elif prop == cv2.CAP_PROP_POS_MSEC:
            self.pos = int(round(value / 1000.0 * self.fps))
        return True

    def grab(self):
        if self.pos >= self.n:
            return False
        self.pos += 1
        return True

    def retrieve(self):
        return True, np.full((2, 4, 3), self.pos - 1, np.uint8)

    def release(self):
        pass


def _video(monkeypatch, n=10, fps=10.0, **kw):
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda path: FakeVideo(path, n, fps))
    return sources.VideoSource("clip.mp4", **kw)


def test_looped_video_time_keeps_running(monkeypatch):
    # the phone's VideoSource adds the played loops to the clip time (loopOffsetUs): a time-gated rule or a scene
    # window that saw the clock jump back to 0 would freeze, or keep its history forever
    frames = list(_video(monkeypatch, step=3, loop=True, max_frames=10))
    assert [f.index for f in frames] == [0, 3, 6, 9, 0, 3, 6, 9, 0, 3]
    assert [round(f.ts, 6) for f in frames] == [0.0, 0.3, 0.6, 0.9, 1.0, 1.3, 1.6, 1.9, 2.0, 2.3]
    assert int(frames[4].image[0, 0, 0]) == 0                   # the second pass starts over at frame 0
    # once through, without loop, the clip time is the file's
    once = list(_video(monkeypatch, step=3))
    assert [round(f.ts, 6) for f in once] == [0.0, 0.3, 0.6, 0.9]


def test_looped_video_with_a_start_offset_and_a_time_scale(monkeypatch):
    frames = list(_video(monkeypatch, step=1, loop=True, start_s=0.5, max_frames=8, time_scale=2.0))
    assert [f.index for f in frames] == [5, 6, 7, 8, 9, 5, 6, 7]
    # each pass picks up one frame (0.1 s of clip, 0.05 s scaled) after the last one
    assert [round(f.ts, 6) for f in frames] == [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]


def test_looped_video_without_frames_ends(monkeypatch):
    assert list(_video(monkeypatch, n=0, loop=True)) == []


# ---------------------------------------------------------------- Prefetch for live sources

class FastSource:
    """Frames as fast as the thread can take them, like a camera while the model is busy."""
    fps = 30.0

    def __init__(self, n):
        self.n = n
        self.released = False

    def __iter__(self):
        for i in range(self.n):
            yield Frame(np.zeros((1, 1, 3), np.uint8), i, i / 30)

    def release(self):
        self.released = True


def test_prefetch_latest_hands_over_the_newest_frames():
    p = Prefetch(FastSource(200), depth=1, latest=True)
    got = []
    for fr in p:
        got.append(fr.index)
        time.sleep(0.01)                                    # a slow model
    p.release()
    assert got[-1] == 199                                   # the end is never lost
    assert got == sorted(got) and len(got) < 200
    assert p.dropped + len(got) == 200


def test_prefetch_default_keeps_every_frame():
    p = Prefetch(FastSource(50), depth=1)
    got = []
    for fr in p:
        got.append(fr.index)
        time.sleep(0.001)
    p.release()
    assert got == list(range(50)) and p.dropped == 0


# ---------------------------------------------------------------- run_video's camera options

def test_run_video_camera_options():
    a = run_video.build_parser().parse_args(["--picamera", "--camera-res", "1640x1232", "--camera-fps", "15"])
    assert a.picamera and a.source is None and a.camera_fps == 15.0
    assert run_video.parse_res(a.camera_res) == (1640, 1232)
    b = run_video.build_parser().parse_args(["/dev/video0", "--camera", "--camera-fourcc", "MJPG"])
    assert (b.source, b.camera, b.camera_fourcc, b.camera_res) == ("/dev/video0", True, "MJPG", "1280x720")


@pytest.mark.parametrize("argv", [[], ["--picamera", "clip.mp4"], ["--picamera", "--camera"]])
def test_run_video_rejects_a_missing_or_double_source(argv, capsys):
    with pytest.raises(SystemExit) as e:
        run_video.main(argv)
    assert e.value.code == 2


def test_run_video_tcp_token_from_the_environment(monkeypatch):
    monkeypatch.setenv("WAZEOMATIC_TCP_TOKEN", "pi-secret-1")
    assert run_video.build_parser().parse_args(["clip.mp4"]).tcp_token == "pi-secret-1"
    monkeypatch.delenv("WAZEOMATIC_TCP_TOKEN")
    assert run_video.build_parser().parse_args(["clip.mp4"]).tcp_token == ""


def test_run_video_opens_the_sources(picamera2, capture):
    a = run_video.build_parser().parse_args(["--picamera", "--step", "1", "--camera-res", "640x480"])
    src, live = run_video.open_source(a, None)
    assert isinstance(src, PiCameraSource) and live
    assert picamera2.instances[0].config["main"]["size"] == (640, 480)
    b = run_video.build_parser().parse_args(["/dev/video0", "--camera", "--camera-fourcc", "MJPG"])
    src, live = run_video.open_source(b, None)
    assert isinstance(src, CameraSource) and live and capture.opened[0].backend == cv2.CAP_V4L2

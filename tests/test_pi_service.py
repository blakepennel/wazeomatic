"""The Pi's systemd unit (tools/pi/) expanded the way systemd does it and parsed by run_video, so a renamed
flag or model breaks here and not on a Pi in a car."""
import re
import shlex
from pathlib import Path

from wazeomatic import run_video

ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT / "tools/pi/wazeomatic@.service"
ENV_EXAMPLE = ROOT / "tools/pi/wazeomatic.env.example"
GRADLE = ROOT / "android/detector/app/build.gradle.kts"


def unit_lines() -> list[str]:
    """The unit's lines with backslash continuations joined and comments dropped."""
    out, cur = [], ""
    for raw in UNIT.read_text(encoding="utf-8").splitlines():
        if not cur and raw.lstrip().startswith(("#", ";")):
            continue
        if raw.endswith("\\"):
            cur += raw[:-1] + " "
            continue
        out.append(cur + raw)
        cur = ""
    return out


def env_file(text: str) -> dict[str, str]:
    env = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k] = " ".join(shlex.split(v))
    return env


def exec_start(instance: str = "pi", overrides: dict | None = None) -> list[str]:
    env: dict[str, str] = {}
    cmd = None
    for line in unit_lines():
        key, _, value = line.partition("=")
        if key == "Environment":
            for assignment in shlex.split(value):
                k, v = assignment.split("=", 1)
                env[k] = v
        elif key == "ExecStart":
            cmd = value
    env.update(env_file(ENV_EXAMPLE.read_text(encoding="utf-8")))     # EnvironmentFile= wins over Environment=
    env.update(overrides or {})
    assert cmd is not None
    argv = []
    for word in shlex.split(cmd.replace("%i", instance)):
        m = re.fullmatch(r"\$(\w+)", word)
        if m:                                       # $VAR: split at whitespace, zero or more words
            argv += env.get(m.group(1), "").split()
        else:                                       # ${VAR}: exactly one word
            argv.append(re.sub(r"\$\{(\w+)\}", lambda g: env.get(g.group(1), ""), word))
    return argv


def phone_model(prefix: str) -> str:
    """The model the Android build bundles first when it exists (build.gradle.kts preferOpen chain)."""
    return re.search(rf'preferOpen\("({prefix}_[^"]+)"', GRADLE.read_text(encoding="utf-8")).group(1)


def test_unit_runs_run_video_from_the_checkout_venv():
    argv = exec_start("pi")
    assert argv[:3] == ["/home/pi/wazeomatic/.venv/bin/python", "-m", "wazeomatic.run_video"]
    assert "WorkingDirectory=/home/%i/wazeomatic" in unit_lines()
    assert "EnvironmentFile=/etc/wazeomatic.env" in unit_lines()


def test_unit_defaults_parse_as_a_pi_camera_run_to_the_phone():
    a = run_video.build_parser().parse_args(exec_start()[3:])
    assert a.picamera and a.source is None and not a.camera
    assert a.event_source == "pi" and a.step == 1 and a.rect and a.threads == 2
    assert a.sink == ["tcp:gateway:8765", "stdout"]


def test_unit_runs_the_models_the_phone_bundles():
    a = run_video.build_parser().parse_args(exec_start()[3:])
    assert Path(a.hazard_model).name == phone_model("hazard") == "hazard_yolo11n_dyn.qdq.onnx"
    assert Path(a.coco_model).name == phone_model("coco") == "coco_yolo11n_dyn.qat.qdq.onnx"
    readme = (ROOT / "models/README.md").read_text(encoding="utf-8")
    assert Path(a.hazard_model).name in readme and Path(a.coco_model).name in readme


def test_token_comes_from_the_environment_only():
    argv = exec_start()
    assert not any("token" in w.lower() for w in argv)
    assert "WAZEOMATIC_TCP_TOKEN" in env_file(ENV_EXAMPLE.read_text(encoding="utf-8"))


def test_usb_camera_and_phone_address_overrides():
    example = re.search(r'#\s+SOURCE_ARGS="([^"]+)"', ENV_EXAMPLE.read_text(encoding="utf-8")).group(1)
    argv = exec_start(overrides={"SOURCE_ARGS": example, "PHONE_HOST": "192.168.1.20", "EXTRA_ARGS": ""})
    a = run_video.build_parser().parse_args(argv[3:])
    assert a.camera and a.source == "/dev/video0" and a.camera_fourcc == "MJPG" and not a.picamera
    assert a.sink == ["tcp:192.168.1.20:8765"]

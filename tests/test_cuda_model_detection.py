"""Regression tests for #92 (CUDA download badge) and #93 (CUDA onboarding)."""
from unittest.mock import MagicMock

import pytest

from debora_whisper import dictation_engine as de
from debora_whisper import device_inventory as inv
from debora_whisper.ui.onboarding import OnboardingWindow

REPO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    import huggingface_hub.constants as hc
    cache = tmp_path / "hub"
    monkeypatch.setattr(hc, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(de, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(inv, "_faster_whisper_repo", lambda m: REPO)
    repo = cache / ("models--" + REPO.replace("/", "--"))
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123")
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (snap / name).write_text("x")
    return snap


def test_cuda_snapshot_present_is_downloaded(hf_cache):
    assert de.is_model_downloaded("turbo", "CUDA") is True
    # On NPU the OpenVINO folder decides (absent here).
    assert de.is_model_downloaded("turbo", "NPU") is False


def test_cuda_snapshot_incomplete_is_not_downloaded(hf_cache):
    (hf_cache / "model.bin").unlink()
    assert de.is_model_downloaded("turbo", "CUDA") is False


def test_openvino_still_honoured_off_cuda(hf_cache):
    d = de.MODEL_DIR / de.MODEL_REGISTRY["turbo"]["local_dir"]
    d.mkdir(parents=True)
    (d / "m.xml").write_text("<net/>")
    (d / "m.bin").write_bytes(b"\0")
    for device in ("NPU", "GPU", "CPU"):
        assert de.is_model_downloaded("turbo", device) is True


def test_parakeet_ignores_cuda_snapshot(hf_cache):
    assert de.is_model_downloaded("parakeet", "CUDA") is False


def _window(device):
    win = OnboardingWindow.__new__(OnboardingWindow)
    win._root = MagicMock()
    win._config = {"model_size": "turbo", "device": device, "sample_rate": 16000,
                   "language": "en"}
    win._on_done = None
    win._win = None
    win._update_ui = MagicMock()
    return win


def test_onboarding_cuda_skips_openvino_warmup(monkeypatch):
    create = MagicMock()
    logs = []
    monkeypatch.setattr(de, "setup_model", lambda *a, **k: None)
    monkeypatch.setattr(de, "create_model", create)
    monkeypatch.setattr(de, "log", logs.append)
    win = _window("CUDA")
    win._run_setup()
    create.assert_not_called()
    assert not any("warm-up failed" in str(m) for m in logs)
    phases = [c.kwargs.get("phase") for c in win._update_ui.call_args_list]
    assert not any(p and "Compiling" in p for p in phases)
    assert "Setup complete!" in phases
    details = [c.kwargs.get("detail") for c in win._update_ui.call_args_list]
    assert any(d and "first time it loads" in d for d in details)


def test_onboarding_npu_still_compiles(monkeypatch, tmp_path):
    model = MagicMock()
    create = MagicMock(return_value=model)
    monkeypatch.setattr(de, "setup_model", lambda *a, **k: tmp_path)
    monkeypatch.setattr(de, "create_model", create)
    monkeypatch.setattr(de, "log", lambda *_: None)
    win = _window("NPU")
    win._run_setup()
    create.assert_called_once()
    assert create.call_args.args[0] == tmp_path
    phases = [c.kwargs.get("phase") for c in win._update_ui.call_args_list]
    assert "Compiling for NPU..." in phases


def test_real_alias_lookup_reads_installed_utils(tmp_path, monkeypatch):
    (tmp_path / "faster_whisper").mkdir()
    (tmp_path / "faster_whisper" / "utils.py").write_text(
        '_MODELS = {"turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",'
        ' "tiny": "Systran/faster-whisper-tiny"}\n', encoding="utf-8")
    dist = MagicMock()
    dist.locate_file = lambda rel: tmp_path / rel
    monkeypatch.setattr("importlib.metadata.distribution", lambda name: dist)
    assert inv._faster_whisper_repo("turbo") == REPO
    assert inv._faster_whisper_repo("tiny") == "Systran/faster-whisper-tiny"
    assert inv._faster_whisper_repo("nope") is None


def _gui(monkeypatch, device, downloaded):
    from debora_whisper import app as appmod
    calls = []

    def fake(key, dev=None):
        calls.append((key, dev))
        return dev == "CUDA" and downloaded

    onboarding = MagicMock()
    monkeypatch.setattr(appmod, "is_model_downloaded", fake)
    monkeypatch.setattr(appmod, "OnboardingWindow", onboarding)
    gui = appmod.GUIApp.__new__(appmod.GUIApp)
    gui._config = {"model_size": "turbo", "device": device}
    gui._version_checker = MagicMock()
    gui._root = MagicMock()
    gui._tray = MagicMock()
    gui._start_engine = MagicMock()
    gui._mainloop = MagicMock()
    return gui, calls, onboarding


@pytest.mark.parametrize("downloaded", [True, False])
def test_startup_onboarding_follows_cuda_snapshot(monkeypatch, downloaded):
    gui, calls, onboarding = _gui(monkeypatch, "CUDA", downloaded)
    gui.run()
    assert calls == [("turbo", "CUDA")]
    assert onboarding.called is (not downloaded)
    assert gui._start_engine.called is downloaded


def _build(monkeypatch, config, nvidia=True):
    """Build the model list with heavy imports forbidden; return seen devices."""
    import importlib.util
    from debora_whisper.ui import settings as st

    def boom(*a, **k):
        raise AssertionError("native import on the UI thread")

    seen = {}
    smi = MagicMock(return_value=nvidia)
    monkeypatch.setattr(de, "has_nvidia_gpu", smi)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object())
    monkeypatch.setattr(de, "import_faster_whisper", boom)
    monkeypatch.setattr(de, "detect_devices", boom)
    from debora_whisper import device_queries
    monkeypatch.setattr(device_queries, "openvino_core", boom)
    monkeypatch.setattr(de, "is_model_downloaded",
                        lambda key, dev=None: seen.setdefault(key, dev) or True)
    win = st.SettingsWindow.__new__(st.SettingsWindow)
    win._config = config
    win._model_rows_frame = MagicMock()
    win._model_rows_frame.winfo_children.return_value = []
    win._get_selected_lang_code = lambda: "en"
    win._model_radio_var = MagicMock()
    win._refresh_model_cards = lambda *a: None
    monkeypatch.setattr(st, "ctk", MagicMock())
    win._build_model_list()
    win._build_model_list()  # language change: no second nvidia-smi
    return seen, smi


def test_model_badge_uses_each_models_own_device(monkeypatch):
    """On a CUDA host whose saved device is NPU (Parakeet), Whisper cards
    still look for the CUDA snapshot, without loading CUDA or OpenVINO."""
    seen, smi = _build(monkeypatch, {
        "device": "NPU", "device_priority": ["CUDA", "NPU", "GPU", "CPU"],
        "model_size": "parakeet"})
    assert seen["turbo"] == "CUDA"
    assert seen["parakeet"] == "NPU"
    assert smi.call_count == 1


def test_model_badge_respects_priority_before_cuda(monkeypatch):
    seen, _ = _build(monkeypatch, {
        "device": "NPU", "device_priority": ["NPU", "CUDA", "CPU"],
        "model_size": "turbo"})
    assert seen["turbo"] == "NPU"


def test_model_badge_without_nvidia(monkeypatch):
    seen, _ = _build(monkeypatch, {
        "device": "NPU", "device_priority": ["CUDA", "NPU", "CPU"],
        "model_size": "turbo"}, nvidia=False)
    assert seen["turbo"] == "NPU"


def test_nvidia_smi_timeout_means_no_gpu(monkeypatch):
    import subprocess
    from debora_whisper import device_queries as dq
    calls = []

    def hang(args, **kw):
        calls.append(kw)
        raise subprocess.TimeoutExpired(args, kw.get("timeout"))

    monkeypatch.setattr(dq, "nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(dq.subprocess, "check_output", hang)
    assert de.has_nvidia_gpu() is False
    assert de.has_nvidia_gpu(return_name=True) is None
    assert calls and all(0 < c["timeout"] <= 10 for c in calls)

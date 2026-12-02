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
    # Without a device the OpenVINO folder decides (absent here).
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

"""Settings window: resizable with a minimum size, and text follows the width."""
import pytest

ctk = pytest.importorskip("customtkinter")

from debora_whisper.ui import settings as st


@pytest.fixture(scope="module")
def root():
    # One Tk root for the module: re-creating Tk in a process is flaky.
    try:
        r = ctk.CTk()
    except Exception as exc:  # no display on this runner
        pytest.skip(f"no display: {exc}")
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture
def window(root, tmp_path, monkeypatch):
    monkeypatch.setenv("DEBORA_WHISPER_NO_MIGRATION", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    win = st.SettingsWindow(root, {}, [{"index": 0, "name": "Test mic"}])
    # Never probe real hardware, voices or the models folder.
    monkeypatch.setattr(win, "_build_model_list", lambda: None)
    monkeypatch.setattr(win, "_voice_choices", lambda: [st._DEFAULT_VOICE])
    win.show()
    win._win.update()
    yield win
    win._win.destroy()


def test_window_is_resizable_with_a_minimum(window):
    w = window._win
    assert w.wm_resizable() == (True, True)
    min_w, min_h = w.wm_minsize()
    assert 0 < min_w <= st._MIN_W and 0 < min_h <= st._MIN_H
    assert min_w < w.winfo_width()


def test_tabs_keep_every_setting_group(window):
    assert list(window._tabs._tab_dict) == ["Dictation", "Model", "Voice chat", "Claude Code"]


def test_wrap_lengths_follow_the_window_width(window, monkeypatch):
    w = window._win
    for target in (560, 900):
        # Simulate the resize: window managers apply geometry asynchronously.
        monkeypatch.setattr(w, "winfo_width", lambda t=target: t)
        window._reflow()  # the debounced job, run directly
        width = target
        assert window._hotkey_hint.cget("wraplength") == width - st._PAGE_MARGIN
        assert window._claude_note.cget("wraplength") == width - st._PAGE_MARGIN
        assert window._version_label.cget("wraplength") == width - st._BOTTOM_MARGIN
        assert window._tabs._segmented_button.cget("width") == width - st._TAB_MARGIN


def test_configure_events_are_debounced(window):
    w = window._win
    w.update()
    window._reflow_job = None
    for _ in range(5):
        window._on_win_configure(type("E", (), {"widget": w})())
    assert window._reflow_job is not None  # one pending job, not five
    w.after_cancel(window._reflow_job)
    window._reflow_job = None

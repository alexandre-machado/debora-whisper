"""Settings window: resizable with a minimum size, and text follows the width."""
import gc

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


@pytest.fixture(params=[1.0, 1.5], ids=["100pct", "150pct"])
def window(request, root, tmp_path, monkeypatch):
    ctk.set_widget_scaling(request.param)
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
    ctk.set_widget_scaling(1.0)
    # Reclaim widget cycles here, on the Tk thread. Left for later, a
    # background thread's GC runs the Tk finalizers, blocks on the Tcl
    # lock and wedges the interpreter-wide collector (gc.collect() then
    # returns 0), so unrelated tests see MagicMock cycles never freed.
    del win
    gc.collect()


def test_window_is_resizable_with_a_minimum(window):
    w = window._win
    assert w.wm_resizable() == (True, True)
    min_w, min_h = w.wm_minsize()
    assert 0 < min_w <= st._MIN_W and 0 < min_h <= st._MIN_H
    assert min_w < w.winfo_width()


def test_tabs_keep_every_setting_group(window):
    assert list(window._tabs._tab_dict) == ["Dictation", "Model", "Voice chat", "Claude Code"]


def _scale(window):
    return ctk.ScalingTracker.get_widget_scaling(window._win)


def test_wrap_lengths_follow_the_window_width(window, monkeypatch):
    w = window._win
    k = _scale(window)
    for target in (560, 900):
        # Simulate the resize: window managers apply geometry asynchronously.
        monkeypatch.setattr(w, "winfo_width", lambda t=target: t)
        window._reflow()  # the debounced job, run directly
        logical = target / k
        assert window._hotkey_hint.cget("wraplength") == pytest.approx(logical - st._PAGE_MARGIN, abs=1)
        assert window._claude_note.cget("wraplength") == pytest.approx(logical - st._PAGE_MARGIN, abs=1)
        assert window._version_label.cget("wraplength") == pytest.approx(logical - st._BOTTOM_MARGIN, abs=1)
        assert window._tabs._segmented_button.cget("width") == pytest.approx(logical - st._TAB_MARGIN, abs=1)


def test_wrapped_text_fits_in_physical_pixels(window):
    """At any scaling, the Tk-level wraplength must stay inside the window."""
    w = window._win
    w.update()
    window._reflow()
    width = w.winfo_width()
    for lbl in (window._hotkey_hint, window._claude_note, window._version_label):
        assert int(lbl._label.cget("wraplength")) < width


def test_ctk_configure_binding_survives(window):
    script = window._win.bind("<Configure>")
    assert "_update_dimensions_event" in script
    assert "_on_win_configure" in script


def test_configure_events_are_debounced(window):
    w = window._win
    w.update()
    if window._reflow_job is not None:
        w.after_cancel(window._reflow_job)
        window._reflow_job = None
    before = len(w.tk.call("after", "info"))
    for _ in range(5):
        window._on_win_configure(type("E", (), {"widget": w})())
    assert len(w.tk.call("after", "info")) == before + 1  # one pending job, not five
    w.after_cancel(window._reflow_job)
    window._reflow_job = None


def test_destroy_cancels_pending_reflow(window):
    w = window._win
    window._on_win_configure(type("E", (), {"widget": w})())
    job = window._reflow_job
    assert job is not None
    window._on_win_destroy(type("E", (), {"widget": w})())
    assert window._reflow_job is None
    assert job not in w.tk.call("after", "info")


def test_folder_and_voice_buttons_not_clipped_at_minimum(window):
    w = window._win
    w.geometry(f"{st._MIN_W}x{st._MIN_H}")
    window._tabs.set("Claude Code")
    w.update()
    for btn in (window._browse_btn, window._home_btn):
        assert btn.winfo_ismapped()
        assert btn.winfo_x() + btn.winfo_width() <= btn.master.winfo_width()
        assert btn.winfo_width() >= btn.winfo_reqwidth()


class _FakeTabs:
    def __init__(self):
        self.current = "A"

    def get(self):
        return self.current

    def set(self, name):
        self.current = name


class _FakeWin:
    def __init__(self, reject):
        self.reject = reject
        self.bound = {}

    def bind(self, seq, fn):
        if seq in self.reject:
            raise st.tk.TclError(f'bad event type or keysym "{seq}"')
        self.bound[seq] = fn


_SHIFT, _CONTROL = 0x0001, 0x0004


def _ev(state):
    return type("E", (), {"state": state})()


def test_tab_keys_survive_missing_iso_left_tab_keysym():
    # Tk on Windows / Python 3.10 has no ISO_Left_Tab keysym.
    fake = type("W", (), {})()
    fake._win = _FakeWin(reject={"<Control-ISO_Left_Tab>"})
    fake._tabs = _FakeTabs()
    st.SettingsWindow._bind_tab_keys(fake, ["A", "B", "C"])
    b = fake._win.bound
    assert "<Control-ISO_Left_Tab>" not in b
    assert b["<Control-Tab>"](_ev(_CONTROL)) == "break"
    assert fake._tabs.current == "B"


def test_tab_direction_follows_the_shift_state_bit():
    fake = type("W", (), {})()
    fake._win = _FakeWin(reject=set())
    fake._tabs = _FakeTabs()
    st.SettingsWindow._bind_tab_keys(fake, ["A", "B", "C"])
    b = fake._win.bound
    # Whichever binding Tk picks, Shift means previous tab.
    for seq in ("<Control-Tab>", "<Control-Shift-Tab>", "<Control-ISO_Left_Tab>"):
        fake._tabs.current = "B"
        b[seq](_ev(_CONTROL | _SHIFT))
        assert fake._tabs.current == "A", seq
        fake._tabs.current = "B"
        b[seq](_ev(_CONTROL))
        assert fake._tabs.current == "C", seq
    fake._tabs.current = "A"
    b["<Control-Tab>"](_ev(_CONTROL | _SHIFT))
    assert fake._tabs.current == "C"  # wrapped backwards


def test_ctrl_shift_tab_steps_back_in_real_window(window):
    w = window._win
    window._tabs.set("Model")
    w.update()
    w.focus_force()
    w.update()
    focused = w.focus_get()
    if focused is None or focused.winfo_toplevel() is not w.winfo_toplevel():
        pytest.skip("window cannot take keyboard focus (non-interactive session)")
    w.event_generate("<Tab>", state=_CONTROL | _SHIFT)
    w.update()
    assert window._tabs.get() == "Dictation"
    w.event_generate("<Tab>", state=_CONTROL)
    w.update()
    assert window._tabs.get() == "Model"

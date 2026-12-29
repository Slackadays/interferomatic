"""Dear PyGui viewer for one Interferomatic bulk record.

The window is a vertical stack: interferogram, optional spectrogram slot,
then the filter and Phazer controls. The spectrogram is not computed.
A full-record FFT does not fit in memory.

The interferogram can also be shown as a stack of center bursts. Each burst
is a row of colored blocks, or a slice in a model that can be turned and
exported.

Samples stay resident as IEEE binary128 volts. Apply allocates one more array of
the same length and can be cancelled. The previous array is dropped, and a
cancelled worker is joined, before that allocation, so three full copies are
not resident together.
"""

from __future__ import annotations

import gc
import json
import sys
import threading
import time
import traceback
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np

from src.bursts import (
    MAX_VIEW_CELLS,
    BurstError,
    colormap_rgba,
    pool_image,
    sample_colors,
    scene_axes,
    snap_stack_shape,
    stack_center_bursts,
    write_glb,
)
from src.filters import (
    FAMILIES,
    MODES,
    FilterError,
    TransformSettings,
    apply_transforms,
    bell_note,
    iir_note,
    plan_transforms,
)
from src.ldfilter import Cancelled, RunState, decimate
from src.record import (
    BulkInfo,
    BulkRecord,
    RecordError,
    inspect_bulk,
    load_bulk,
    retarget,
    slice_overview,
    window_indices,
)

# Same cap Interferomatic uses for a time-domain trace.
PLOT_MAX = 65536
INLINE_MAX = 20_000_000
_LOD_DELAY_S = 0.08
_CUSHION = 512 * 1024 * 1024

PHAZER_ROOT = Path(__file__).resolve().parents[1]
PARENT_CONFIG = PHAZER_ROOT.parent / "config.json"
PHAZER_CONFIG = PHAZER_ROOT / "config.json"
FONT_DIR = PHAZER_ROOT.parent / "src"

_STATUS = (220, 220, 220, 255)
_STATUS_ERROR = (255, 120, 120, 255)
_NOTE = (190, 190, 190, 255)

_HILBERT_NOTE = (
    "Magnitude of the analytic signal after the filters. "
    "A long record is transformed in overlapping blocks, because one "
    "128-bit FFT of the whole file does not fit in memory."
)
_ORDER_NOTE = (
    "Transforms run on the whole record, in order: high/low pass, bell, "
    "Hilbert envelope."
)

_VIEW_RECORD = "Whole record"
_VIEW_IMAGE = "Center-burst image"
_VIEW_MODEL = "Center-burst model"
# Heatmaps larger than this are averaged down so the plot stays responsive.
_HEAT_CELLS = 1_500_000

_INPUT_TYPES = frozenset(
    {
        "mvAppItemType::mvInputText",
        "mvAppItemType::mvInputInt",
        "mvAppItemType::mvInputFloat",
        "mvAppItemType::mvInputDouble",
        "mvAppItemType::mvCombo",
    }
)

_SCALE_PRESETS = (
    ("Tiny", 0.25),
    ("Small", 0.35),
    ("Medium", 0.50),
    ("Large", 0.75),
    ("Full (4K)", 1.00),
)


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f}"


def _meminfo() -> tuple[int, int] | None:
    """Return ``(MemAvailable, SwapFree)`` in bytes."""
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    mem = None
    swap = 0
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            mem = int(line.split()[1]) * 1024
        elif line.startswith("SwapFree:"):
            swap = int(line.split()[1]) * 1024
    if mem is None:
        return None
    return mem, swap


def load_font_scale() -> float:
    """Phazer's own config wins. Otherwise seed from Interferomatic, else 0.5."""
    for path in (PHAZER_CONFIG, PARENT_CONFIG):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        scale = data.get("font_scale")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            continue
        if scale > 0:
            return float(scale)
    return 0.5


def save_font_scale(scale: float) -> None:
    """Write the scale to ``phazer/config.json`` only."""
    data: dict = {}
    if PHAZER_CONFIG.is_file():
        try:
            loaded = json.loads(PHAZER_CONFIG.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = {}
        if isinstance(loaded, dict):
            data = loaded
    data["font_scale"] = float(scale)
    PHAZER_CONFIG.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def bind_input_fonts() -> None:
    """Inconsolata on text inputs, number inputs, and dropdowns only."""
    if not dpg.does_item_exist("input_font"):
        return
    for item in dpg.get_all_items():
        if dpg.get_item_type(item) in _INPUT_TYPES:
            dpg.bind_item_font(item, "input_font")


def _strip_dialog_star_suffix(path: str) -> str:
    if not isinstance(path, str):
        return ""
    path = path.strip()
    if path.endswith(".*"):
        return path[:-2]
    return path


def path_from_file_dialog(app_data) -> str:
    """Real path from a Dear PyGui file-dialog callback.

    With the ``.*`` filter, ``file_path_name`` becomes ``name.*``. The path
    that was clicked is in ``selections``.
    """
    if isinstance(app_data, dict):
        raw = app_data.get("file_path_name", "")
        if not isinstance(raw, str):
            raw = ""
        stripped = _strip_dialog_star_suffix(raw)
        stem = Path(stripped).stem if stripped else ""
        selections = app_data.get("selections") or {}
        if isinstance(selections, dict) and stem:
            for name, selected in selections.items():
                if not isinstance(selected, str) or not selected.strip():
                    continue
                selected = selected.strip()
                if Path(selected).stem == stem or Path(str(name)).stem == stem:
                    return selected
        return stripped
    if isinstance(app_data, str):
        return _strip_dialog_star_suffix(app_data)
    return ""


def show_scale_chooser(default_scale: float, on_done) -> None:
    """Non-blocking scale chooser. The caller already owns the frame loop."""
    if dpg.does_item_exist("scale_window"):
        dpg.focus_item("scale_window")
        return

    state = {"scale": float(default_scale)}

    def apply_scale(scale: float) -> None:
        state["scale"] = float(scale)
        dpg.set_global_font_scale(state["scale"])
        if dpg.does_item_exist("scale_value_text"):
            dpg.set_value("scale_value_text", f"Current scale: {state['scale']:.2f}")
        if dpg.does_item_exist("scale_slider"):
            dpg.set_value("scale_slider", state["scale"])

    def on_continue() -> None:
        scale = state["scale"]
        if dpg.does_item_exist("scale_window"):
            dpg.delete_item("scale_window")
        on_done(scale)

    with dpg.window(
        label="UI Scale",
        tag="scale_window",
        modal=True,
        no_close=True,
        no_collapse=True,
        width=1100,
        height=720,
        pos=(80, 80),
    ):
        dpg.add_text("Choose a UI scale that looks good on this display.")
        dpg.add_text("The preview updates live. The choice is saved for next time.")
        dpg.add_spacer(height=8)
        dpg.add_text(f"Current scale: {default_scale:.2f}", tag="scale_value_text")
        dpg.add_slider_float(
            label="Custom scale",
            tag="scale_slider",
            default_value=default_scale,
            min_value=0.15,
            max_value=1.25,
            width=480,
            callback=lambda s, a: apply_scale(a),
            format="%.2f",
        )
        dpg.add_spacer(height=8)
        def on_preset(sender, app_data, user_data):
            apply_scale(user_data)

        with dpg.group(horizontal=True):
            for label, scale in _SCALE_PRESETS:
                dpg.add_button(
                    label=f"{label} ({scale:.2f})",
                    callback=on_preset,
                    user_data=scale,
                )
        dpg.add_spacer(height=12)
        dpg.add_separator()
        dpg.add_spacer(height=8)
        dpg.add_text("Preview")
        dpg.add_text("Sample heading — Phazer")
        dpg.add_button(label="Sample Button")
        dpg.add_input_int(label="Sample input", default_value=100000, width=360)
        dpg.add_spacer(height=12)
        dpg.add_button(
            label="Continue",
            callback=lambda s=None, a=None, u=None: on_continue(),
            width=200,
        )
    bind_input_fonts()


def _settings_key(settings: TransformSettings) -> tuple:
    return (
        bool(settings.bell),
        float(settings.bell_hz),
        float(settings.bell_q),
        float(settings.bell_gain_db),
        bool(settings.iir),
        str(settings.iir_mode),
        str(settings.iir_family),
        int(settings.iir_slope),
        float(settings.iir_hz),
        bool(settings.hilbert),
        float(settings.sample_rate_hz),
    )


def _xy(x, y) -> list:
    return [
        np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel()),
        np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel()),
    ]


def _padded_y(chunks: list) -> tuple[float, float] | None:
    lows = []
    highs = []
    for values in chunks:
        if values is None or len(values) == 0:
            continue
        lo = float(np.min(values))
        hi = float(np.max(values))
        if np.isfinite(lo) and np.isfinite(hi):
            lows.append(lo)
            highs.append(hi)
    if not lows:
        return None
    lo = min(lows)
    hi = max(highs)
    span = hi - lo
    if span <= 0.0:
        span = max(abs(hi), 1e-9)
    pad = 0.08 * span
    return lo - pad, hi + pad


class PhazerApp:
    def __init__(self, startup: Path | None):
        self.startup = startup
        self.font_scale = load_font_scale()
        self.record: BulkRecord | None = None
        self.processed: np.ndarray | None = None
        self.proc_is_envelope = False
        self.raw_overview = None
        self.proc_overview = None
        self.load_seconds: float | None = None
        self.applied_key = None
        self.generation = 0
        self.thread: threading.Thread | None = None
        self.run_state: RunState | None = None
        self.job_kind = ""
        self.opening: str | None = None
        self.user_cleared = False
        self.tight = False
        self.updating = False
        self.lock = threading.Lock()
        self.stage = ""
        self.inbox = None
        self._limits = None
        self._viewport = (0, 0)
        self._force_frames = 0
        self._unlock = False
        self._y_limits = None
        self._y_frames = 0
        self._y_unlock = False
        self._last_y = None
        self._view_key = None
        self._view_stamp = 0.0
        self._view_precise = False
        self._frame = 0
        self.stack = None
        self.stack_uses_filtered = False
        self._yaw = 1.08
        self._pitch = -0.31
        self._dist = 4.4
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._orbit = False
        self._pan_drag = False
        self._burst_fit = 0
        self._heat_reduced = False
        self._model_reduced = False
        self._heat_rows = 0

    def run(self, on_frame=None) -> None:
        try:
            self._build()
            while dpg.is_dearpygui_running():
                self._poll()
                self._process_axes()
                size = (
                    int(dpg.get_viewport_client_width() or 0),
                    int(dpg.get_viewport_client_height() or 0),
                )
                # The first frames are still settling after maximize, and the
                # note wrap changes the control height one frame later.
                if self._frame < 40 or self._frame % 15 == 0 or size != self._viewport:
                    self._viewport = size
                    self._layout()
                self._frame += 1
                if on_frame is not None and on_frame(self):
                    dpg.stop_dearpygui()
                dpg.render_dearpygui_frame()
        finally:
            if self.run_state is not None:
                self.run_state.cancel.value = 1
            try:
                dpg.destroy_context()
            except Exception:
                pass

    def _build(self) -> None:
        dpg.create_context()
        dpg.create_viewport(title="Phazer", vsync=True)
        gothic = FONT_DIR / "ScienceGothic-Medium.ttf"
        mono = FONT_DIR / "Inconsolata-Light.ttf"
        if not gothic.is_file() or not mono.is_file():
            raise FileNotFoundError(f"Fonts not found in {FONT_DIR}")
        with dpg.font_registry():
            default_font = dpg.add_font(str(gothic), 80)
            dpg.add_font(str(gothic), 65, tag="small_font")
            # Global font scale still applies. Themes cannot set a typeface.
            dpg.add_font(str(mono), 60, tag="input_font")
        dpg.bind_font(default_font)
        with dpg.theme(tag="global_theme"):
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(
                    dpg.mvStyleVar_FrameRounding, 5, category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_style(
                    dpg.mvStyleVar_WindowPadding, 20, 10, category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_style(
                    dpg.mvStyleVar_FramePadding, 15, 6, category=dpg.mvThemeCat_Core
                )
                # Two traces share the interferogram, so the stroke stays lighter
                # than Interferomatic's single-trace weight of 4.
                dpg.add_theme_style(
                    dpg.mvPlotStyleVar_LineWeight,
                    2.5,
                    category=dpg.mvThemeCat_Plots,
                )
        dpg.bind_theme("global_theme")
        with dpg.colormap_registry():
            dpg.add_colormap(
                colormap_rgba(), qualitative=False, tag="burst_cmap"
            )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_global_font_scale(self.font_scale)
        print(f"Using font scale: {self.font_scale:.2f}")

        desktop = Path.home() / "Desktop"
        with dpg.window(label="Phazer", tag="main_window", no_scrollbar=True):
            dpg.add_file_dialog(
                label="Open bulk record",
                directory_selector=False,
                show=False,
                callback=self.on_file,
                tag="file_dialog",
                modal=True,
                width=1400,
                height=800,
                default_path=str(desktop if desktop.is_dir() else Path.home()),
            )
            dpg.add_file_extension(
                ".bin", parent="file_dialog", custom_text="Bulk (*.bin)"
            )
            dpg.add_file_extension(
                ".*", parent="file_dialog", custom_text="All files (*.*)"
            )
            dpg.add_file_dialog(
                label="Export center-burst model",
                directory_selector=False,
                show=False,
                callback=self.on_export_file,
                tag="export_dialog",
                modal=True,
                width=1400,
                height=800,
                default_filename="center_bursts.glb",
            )
            dpg.add_file_extension(
                ".glb", parent="export_dialog", custom_text="glTF (*.glb)"
            )

            with dpg.child_window(
                tag="plot_child",
                width=-1,
                height=-640,
                border=False,
                autosize_x=False,
                autosize_y=False,
            ):
                # Each view is its own group. Hiding the subplot itself leaves
                # the interferogram on screen and pushes the other views below it.
                with dpg.group(tag="record_view"):
                    with dpg.subplots(
                        1,
                        1,
                        label="",
                        tag="plot_subplots",
                        width=-1,
                        height=-1,
                        row_ratios=(1.0,),
                        no_title=True,
                    ):
                        with dpg.plot(
                            label="Interferogram",
                            tag="interferogram",
                            width=-1,
                            height=-1,
                        ):
                            dpg.add_plot_legend()
                            dpg.add_plot_axis(dpg.mvXAxis, label="time (s)", tag="x_axis")
                            dpg.add_plot_axis(dpg.mvYAxis, label="volts", tag="y_axis")
                            dpg.add_line_series(
                                [0.0],
                                [0.0],
                                label="Raw",
                                parent="y_axis",
                                tag="raw_series",
                                show=False,
                            )
                            dpg.add_line_series(
                                [0.0],
                                [0.0],
                                label="Filtered",
                                parent="y_axis",
                                tag="proc_series",
                                show=False,
                            )
                        with dpg.plot(
                            label="Spectrogram — full-record FFT does not fit in memory",
                            tag="spec_plot",
                            show=False,
                            width=-1,
                            height=-1,
                        ):
                            dpg.add_plot_axis(dpg.mvXAxis, label="time (s)", tag="spec_x")
                            dpg.add_plot_axis(
                                dpg.mvYAxis, label="frequency", tag="spec_y"
                            )
                with dpg.group(tag="burst_image_view", show=False):
                    with dpg.plot(
                        label="Center bursts",
                        tag="burst_plot",
                        width=-1,
                        height=-1,
                    ):
                        dpg.add_plot_axis(
                            dpg.mvXAxis,
                            label="samples from center",
                            tag="burst_x",
                        )
                        with dpg.plot_axis(
                            dpg.mvYAxis, label="center burst", tag="burst_y"
                        ):
                            dpg.add_heat_series(
                                [0.0],
                                1,
                                1,
                                tag="burst_heat",
                                scale_min=-1.0,
                                scale_max=1.0,
                                bounds_min=(0.0, 0.0),
                                bounds_max=(1.0, 1.0),
                                # An empty format leaves the cells as color only.
                                # A format string is drawn in the middle of every block.
                                format="",
                            )
                    dpg.bind_colormap("burst_plot", "burst_cmap")
                # Triangles, not a software raster: one matrix turns the stack.
                with dpg.group(tag="burst_model_view", show=False):
                    with dpg.drawlist(tag="burst_draw", width=10, height=10):
                        with dpg.draw_layer(
                            tag="burst_layer",
                            depth_clipping=True,
                            perspective_divide=True,
                            cull_mode=dpg.mvCullMode_None,
                        ):
                            dpg.set_clip_space("burst_layer", 0, 0, 10, 10, -1.0, 1.0)
                            # draw_node is a context manager. Calling it without
                            # `with` does not leave a node to attach the slices to.
                            with dpg.draw_node(tag="burst_node"):
                                pass

            with dpg.child_window(tag="control_child", width=-1, height=-1, border=False):
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Open", tag="open_button", callback=self.on_open)
                    dpg.add_input_text(
                        tag="path_input",
                        hint="Path to a bulk .bin file",
                        callback=self.on_path,
                        width=-1,
                        on_enter=True,
                    )
                dpg.add_combo(
                    tag="channel_combo",
                    items=["Channel 1"],
                    default_value="Channel 1",
                    callback=self.on_channel,
                    width=360,
                    show=False,
                )
                self._note("record_summary", "")
                dpg.add_separator()
                with dpg.table(
                    header_row=True,
                    resizable=True,
                    policy=dpg.mvTable_SizingStretchSame,
                    borders_innerV=True,
                ):
                    dpg.add_table_column(label="Bell")
                    dpg.add_table_column(label="High / low pass")
                    dpg.add_table_column(label="Hilbert")
                    dpg.add_table_column(label="Phazer")
                    with dpg.table_row():
                        with dpg.table_cell():
                            dpg.add_checkbox(
                                label="Bell",
                                tag="bell_enabled",
                                default_value=False,
                                callback=self.on_setting,
                            )
                            self._label("Center (Hz)")
                            dpg.add_input_double(
                                tag="bell_hz",
                                default_value=1_000_000.0,
                                width=-1,
                                format="%.6g",
                                callback=self.on_setting,
                            )
                            self._label("Q")
                            dpg.add_input_double(
                                tag="bell_q",
                                default_value=1.0,
                                width=-1,
                                format="%.4g",
                                step=0.1,
                                callback=self.on_setting,
                            )
                            self._label("Gain (dB)")
                            dpg.add_input_double(
                                tag="bell_gain",
                                default_value=6.0,
                                width=-1,
                                format="%+.4g",
                                step=0.5,
                                callback=self.on_setting,
                            )
                            self._note("bell_note", "")
                        with dpg.table_cell():
                            dpg.add_checkbox(
                                label="High / low pass",
                                tag="iir_enabled",
                                default_value=False,
                                callback=self.on_setting,
                            )
                            self._label("Mode")
                            dpg.add_combo(
                                tag="iir_mode",
                                items=list(MODES),
                                default_value="High pass",
                                width=-1,
                                callback=self.on_setting,
                            )
                            self._label("Family")
                            dpg.add_combo(
                                tag="iir_family",
                                items=list(FAMILIES),
                                default_value="Butterworth",
                                width=-1,
                                callback=self.on_setting,
                            )
                            self._label("Slope (dB/octave)")
                            dpg.add_input_int(
                                tag="iir_slope",
                                default_value=24,
                                width=-1,
                                step=6,
                                callback=self.on_setting,
                            )
                            self._label("Cutoff (Hz)")
                            dpg.add_input_double(
                                tag="iir_hz",
                                default_value=1000.0,
                                width=-1,
                                format="%.6g",
                                callback=self.on_setting,
                            )
                            self._note("iir_note", "")
                        with dpg.table_cell():
                            dpg.add_checkbox(
                                label="Hilbert envelope",
                                tag="hilbert_enabled",
                                default_value=False,
                                callback=self.on_setting,
                            )
                            self._note("hilbert_note", _HILBERT_NOTE)
                        with dpg.table_cell():
                            self._label("Display")
                            dpg.add_combo(
                                tag="display_mode",
                                items=[_VIEW_RECORD, _VIEW_IMAGE, _VIEW_MODEL],
                                default_value=_VIEW_RECORD,
                                width=-1,
                                callback=self.on_display,
                            )
                            self._label("Sample rate (Hz)")
                            dpg.add_input_double(
                                tag="sample_rate",
                                default_value=100_000_000.0,
                                width=-1,
                                format="%.6g",
                                callback=self.on_rate,
                            )
                            dpg.add_checkbox(
                                label="Show raw",
                                tag="show_raw",
                                default_value=True,
                                callback=self.on_show,
                            )
                            dpg.add_checkbox(
                                label="Show filtered trace",
                                tag="show_proc",
                                default_value=True,
                                callback=self.on_show,
                            )
                            dpg.add_checkbox(
                                label="Show spectrogram",
                                tag="show_spec",
                                default_value=False,
                                callback=self.on_spectrogram,
                            )
                            dpg.add_separator()
                            self._label("Center width (samples)")
                            dpg.add_input_int(
                                tag="burst_width",
                                default_value=4096,
                                width=-1,
                                step=128,
                                callback=self.on_burst_param,
                                user_data="width",
                            )
                            self._label("Bucket (samples)")
                            dpg.add_input_int(
                                tag="burst_bucket",
                                default_value=8,
                                width=-1,
                                step=1,
                                callback=self.on_burst_param,
                                user_data="bucket",
                            )
                            self._label("Colored blocks")
                            dpg.add_input_int(
                                tag="burst_blocks",
                                default_value=512,
                                width=-1,
                                step=16,
                                callback=self.on_burst_param,
                                user_data="blocks",
                            )
                            dpg.add_checkbox(
                                label="Use filtered trace",
                                tag="burst_filtered",
                                default_value=False,
                                show=False,
                                callback=self.on_burst_source,
                            )
                            self._note("burst_note", "")
                            dpg.add_button(
                                label="Show stack",
                                tag="stack_button",
                                width=-1,
                                callback=self.on_show_stack,
                            )
                            dpg.add_button(
                                label="Export model",
                                tag="export_button",
                                width=-1,
                                callback=self.on_export,
                            )
                            dpg.add_button(
                                label="Reset view",
                                width=-1,
                                callback=self.on_reset_view,
                            )
                            dpg.add_button(
                                label="Change scale",
                                width=-1,
                                callback=self.on_scale,
                            )
                            dpg.add_button(
                                label="Fullscreen",
                                width=-1,
                                callback=self.on_fullscreen,
                            )
                self._note("order_note", _ORDER_NOTE)
                with dpg.table(header_row=False, policy=dpg.mvTable_SizingStretchProp):
                    dpg.add_table_column(init_width_or_weight=2.0)
                    dpg.add_table_column(init_width_or_weight=1.0)
                    dpg.add_table_column(init_width_or_weight=1.0)
                    with dpg.table_row():
                        with dpg.table_cell():
                            dpg.add_button(
                                label="Apply",
                                tag="apply_button",
                                width=-1,
                                callback=self.on_apply,
                            )
                        with dpg.table_cell():
                            dpg.add_button(
                                label="Cancel",
                                tag="cancel_button",
                                width=-1,
                                callback=self.on_cancel,
                            )
                        with dpg.table_cell():
                            dpg.add_button(
                                label="Clear",
                                tag="clear_button",
                                width=-1,
                                callback=self.on_clear,
                            )
                with dpg.tooltip("apply_button"):
                    dpg.add_text(
                        "Filter the whole record on a background thread.\n"
                        "Forward and back, so peaks stay lined up with the raw trace.\n"
                        "Apply keeps a second 128-bit copy of the record."
                    )
                with dpg.tooltip("cancel_button"):
                    dpg.add_text("Stop the load or the transform.")
                with dpg.tooltip("clear_button"):
                    dpg.add_text("Drop the transformed trace and show the raw record.")
                with dpg.tooltip("stack_button"):
                    dpg.add_text(
                        "Find each center burst and stack a window around it.\n"
                        "The image is one row per burst. The model stacks the\n"
                        "slices along the horizontal axis."
                    )
                with dpg.tooltip("export_button"):
                    dpg.add_text("Save the stack as a glTF model (.glb).")
                dpg.add_progress_bar(
                    tag="progress",
                    default_value=0.0,
                    width=-1,
                    overlay="",
                    show=False,
                )
                self._note("status", "Open a bulk file to begin.")

            with dpg.window(
                label="Phazer",
                tag="error_window",
                modal=True,
                show=False,
                width=880,
                height=280,
            ):
                dpg.add_text("", tag="error_text", wrap=820)
                dpg.add_spacer(height=8)
                dpg.add_button(
                    label="Close",
                    width=160,
                    callback=lambda s=None, a=None, u=None: dpg.hide_item("error_window"),
                )

        self._bind_series_themes()
        with dpg.handler_registry(tag="burst_handlers"):
            dpg.add_mouse_click_handler(
                button=dpg.mvMouseButton_Left,
                callback=self.on_model_press,
                user_data="orbit",
            )
            dpg.add_mouse_click_handler(
                button=dpg.mvMouseButton_Right,
                callback=self.on_model_press,
                user_data="pan",
            )
            dpg.add_mouse_release_handler(callback=self.on_model_release)
            dpg.add_mouse_drag_handler(
                button=dpg.mvMouseButton_Left,
                threshold=0.0,
                callback=self.on_model_orbit,
            )
            dpg.add_mouse_drag_handler(
                button=dpg.mvMouseButton_Right,
                threshold=0.0,
                callback=self.on_model_pan,
            )
            dpg.add_mouse_wheel_handler(callback=self.on_model_zoom)
        for tag in (
            "interferogram",
            "spec_plot",
            "burst_plot",
            "record_summary",
            "status",
            "order_note",
        ):
            if dpg.does_item_exist(tag):
                dpg.bind_item_font(tag, "small_font")
        bind_input_fonts()
        self._style_processed()
        self._refresh_notes()
        self._refresh_burst_note()
        self._sync_buttons()
        dpg.maximize_viewport()
        dpg.set_primary_window("main_window", True)
        for _ in range(2):
            dpg.render_dearpygui_frame()
        self._layout()
        if self.startup is not None:
            self.open_path(self.startup)

    def _label(self, text: str):
        item = dpg.add_text(text)
        dpg.bind_item_font(item, "small_font")
        return item

    def _note(self, tag: str, text: str):
        item = dpg.add_text(text, tag=tag, wrap=360, color=_NOTE)
        dpg.bind_item_font(item, "small_font")
        return item

    def _bind_series_themes(self) -> None:
        colors = {
            "raw_theme": (80, 180, 255, 255),
            "filtered_theme": (255, 176, 46, 255),
            "envelope_theme": (80, 220, 140, 255),
        }
        for tag, color in colors.items():
            with dpg.theme(tag=tag):
                with dpg.theme_component(dpg.mvLineSeries):
                    dpg.add_theme_color(
                        dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots
                    )
        dpg.bind_item_theme("raw_series", "raw_theme")
        dpg.bind_item_theme("proc_series", "filtered_theme")

    def _layout(self) -> None:
        if not dpg.does_item_exist("plot_child"):
            return
        width = int(dpg.get_viewport_client_width() or 0)
        height = int(dpg.get_viewport_client_height() or 0)
        column = max(220, width // 4 - 40) if width else 320
        if dpg.does_item_exist("bell_enabled") and dpg.does_item_exist("iir_enabled"):
            bell_x = int(dpg.get_item_pos("bell_enabled")[0])
            iir_x = int(dpg.get_item_pos("iir_enabled")[0])
            if iir_x > bell_x + 80:
                column = max(180, iir_x - bell_x - 28)
        for tag in ("bell_note", "iir_note", "hilbert_note", "burst_note"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, wrap=int(column))
        for tag in ("status", "record_summary", "order_note", "error_text"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, wrap=max(240, width - 64))
        # Leave the plot at least ~320 px. Give the controls the rest when
        # their content fits, so Apply is on screen; otherwise they scroll.
        content = 0
        if dpg.does_item_exist("status"):
            pos = dpg.get_item_pos("status")
            size = dpg.get_item_rect_size("status")
            content = int(pos[1] + size[1] + 20)
        scale = float(dpg.get_global_font_scale() or self.font_scale or 0.75)
        reserve = content if content > 80 else int(round(760 * scale / 0.75))
        if height > 0:
            reserve = min(reserve, max(220, height - 320))
        dpg.configure_item("plot_child", height=-max(200, int(reserve)))
        self._layout_burst_view()

    def _assign(self, tag: str, value) -> None:
        self.updating = True
        try:
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, value)
        finally:
            self.updating = False

    def set_status(self, text: str, error: bool = False) -> None:
        if dpg.does_item_exist("status"):
            dpg.set_value("status", text)
            dpg.configure_item("status", color=_STATUS_ERROR if error else _STATUS)

    def _set_stage(self, text: str) -> None:
        with self.lock:
            self.stage = text

    def _post(self, generation: int, message) -> None:
        with self.lock:
            if generation != self.generation:
                return
            self.inbox = message

    def _consider_memory(self, need: int, freeing: int, action: str) -> str:
        found = _meminfo()
        if found is None:
            self.tight = False
            return "ok"
        mem, swap = found
        reclaim = max(0, int(freeing))
        usable = mem + swap + reclaim
        data = max(0, int(need) - _CUSHION)
        if mem + reclaim >= need:
            self.tight = False
            return "ok"
        if usable >= need:
            self.tight = True
            return "tight"
        self.tight = False
        self.set_status(
            f"Not enough memory to {action}. "
            f"It needs about {_gb(data)} GB, and about {_gb(usable)} GB is available.",
            error=True,
        )
        print(
            f"Phazer: not enough memory to {action} "
            f"(need {_gb(data)} GB, available {_gb(usable)} GB)",
            file=sys.stderr,
        )
        return "no"

    def _freeing_for_load(self) -> int:
        freeing = 0
        if self.record is not None:
            freeing += int(self.record.volts.nbytes)
        if self.processed is not None:
            freeing += int(self.processed.nbytes)
        alive = self.thread is not None and self.thread.is_alive()
        if alive and self.job_kind == "apply" and self.record is not None:
            freeing += int(self.record.volts.nbytes)
        return freeing

    def _sync_buttons(self) -> None:
        running = self.thread is not None and self.thread.is_alive()
        if dpg.does_item_exist("apply_button"):
            dpg.configure_item(
                "apply_button", enabled=self.record is not None and not running
            )
        if dpg.does_item_exist("cancel_button"):
            dpg.configure_item("cancel_button", enabled=running)
        if dpg.does_item_exist("clear_button"):
            dpg.configure_item("clear_button", enabled=True)
        if dpg.does_item_exist("open_button"):
            dpg.configure_item("open_button", enabled=True)
        if dpg.does_item_exist("stack_button"):
            dpg.configure_item(
                "stack_button", enabled=self.record is not None and not running
            )
        if dpg.does_item_exist("export_button"):
            dpg.configure_item(
                "export_button", enabled=self.stack is not None and not running
            )

    def _poll(self) -> None:
        with self.lock:
            stage = self.stage
            inbox = self.inbox
            self.inbox = None
        if inbox is not None:
            self._handle(inbox)
            self._sync_buttons()
            return
        running = self.thread is not None and self.thread.is_alive()
        if running:
            cancelled = self.run_state is not None and self.run_state.cancelled
            if cancelled or stage == "Stopping":
                self.set_status("Stopping…", error=False)
                fraction = 0.0
            else:
                fraction = 0.0 if self.run_state is None else self.run_state.fraction()
                suffix = "  · using swap" if self.tight else ""
                label = stage or "Working"
                self.set_status(f"{label}  {fraction * 100:.0f}%{suffix}", error=False)
            if dpg.does_item_exist("progress"):
                dpg.show_item("progress")
                dpg.set_value("progress", float(fraction))
                dpg.configure_item("progress", overlay=f"{fraction * 100:.0f}%")
        elif dpg.does_item_exist("progress"):
            dpg.hide_item("progress")
        self._sync_buttons()

    def _handle(self, inbox) -> None:
        kind = inbox[0]
        self.opening = None
        if kind == "cancel":
            if self.user_cleared:
                self.user_cleared = False
                self.set_status("Transforms cleared.", error=False)
            else:
                self.set_status("Stopped.", error=False)
                print("Phazer: stopped", file=sys.stderr)
            self._redraw()
            return
        if kind == "user":
            self.set_status(str(inbox[1]), error=True)
            print(f"Phazer: {inbox[1]}", file=sys.stderr)
            return
        if kind == "error":
            exc = inbox[1]
            self.set_status(str(exc), error=True)
            self._show_error(exc)
            return
        if kind == "load":
            _kind, record, index, volts, elapsed = inbox
            self._install_load(record, index, volts, elapsed)
            return
        if kind == "apply":
            _kind, array, envelope, index, volts, key, elapsed = inbox
            self._install_apply(array, envelope, index, volts, key, elapsed)
            return
        if kind == "stack":
            _kind, stack, filtered, elapsed = inbox
            self._install_stack(stack, filtered, elapsed)

    def _show_error(self, exc: BaseException) -> None:
        text = str(exc).strip() or exc.__class__.__name__
        if dpg.does_item_exist("error_text"):
            dpg.set_value("error_text", text)
        if dpg.does_item_exist("error_window"):
            dpg.show_item("error_window")

    def _cancel_job(self) -> None:
        if self.run_state is not None:
            self.run_state.cancel.value = 1

    def open_path(self, path) -> None:
        data = Path(path).expanduser()
        try:
            info = inspect_bulk(data)
        except RecordError as exc:
            self.set_status(str(exc), error=True)
            print(f"Phazer: {exc}", file=sys.stderr)
            return
        decision = self._consider_memory(
            info.n_samples * 18 + _CUSHION,
            self._freeing_for_load(),
            "load this record as 128-bit floats",
        )
        if decision == "no":
            return
        self._begin_load(info)

    def _begin_load(self, info: BulkInfo) -> None:
        self._cancel_job()
        self.generation += 1
        generation = self.generation
        previous = self.thread
        state = RunState()
        self.run_state = state
        self.job_kind = "load"
        self.user_cleared = False
        self.opening = str(info.path)
        self.record = None
        self.processed = None
        self.proc_is_envelope = False
        self.raw_overview = None
        self.proc_overview = None
        self.applied_key = None
        self.load_seconds = None
        self._drop_stack()
        self._set_stage("Reading")
        self._assign("path_input", str(info.path))
        try:
            dpg.set_viewport_title(f"Phazer — {info.path.name}")
        except Exception:
            pass
        self._hide_series()
        self._refresh_summary()
        self.thread = threading.Thread(
            target=self._load_worker,
            args=(info, generation, state, previous),
            name="phazer-load",
            daemon=True,
        )
        self.thread.start()
        self._sync_buttons()

    def _load_worker(self, info, generation, state, previous) -> None:
        try:
            if previous is not None and previous.is_alive():
                self._set_stage("Stopping")
                previous.join()
            # The UI has dropped its arrays. Free them before the new record.
            gc.collect()
            state.throw_if_cancelled()
            started = time.perf_counter()
            record = load_bulk(info, state, stage=self._set_stage)
            state.throw_if_cancelled()
            self._set_stage("Building overview")
            index, volts = decimate(record.volts, PLOT_MAX)
            state.throw_if_cancelled()
            elapsed = time.perf_counter() - started
            self._post(generation, ("load", record, index, volts, elapsed))
        except Cancelled:
            self._post(generation, ("cancel", None))
        except MemoryError:
            self._post(
                generation,
                ("user", "Not enough memory to load this record as 128-bit floats."),
            )
        except (RecordError, FilterError, OSError) as exc:
            self._post(generation, ("user", str(exc)))
        except Exception as exc:
            traceback.print_exc()
            self._post(generation, ("error", exc))

    def _install_load(self, record, index, volts, elapsed: float) -> None:
        self.record = record
        self.raw_overview = (index, volts)
        self.processed = None
        self.proc_overview = None
        self.proc_is_envelope = False
        self.applied_key = None
        self.load_seconds = float(elapsed)
        self.tight = False
        self._assign("path_input", str(record.info.path))
        self._assign("sample_rate", float(record.sample_rate_hz))
        self._sync_channels()
        self._style_processed()
        self._refresh_summary()
        self._refresh_notes()
        self._request_reset()
        self.set_status("Ready.", error=False)
        print(
            f"Loaded {record.info.path} "
            f"({record.n_samples} samples, binary128) in {elapsed:.2f} s"
        )

    def _sync_channels(self) -> None:
        if not dpg.does_item_exist("channel_combo"):
            return
        info = None if self.record is None else self.record.info
        if info is None or len(info.channels) < 2:
            dpg.configure_item("channel_combo", show=False)
            return
        items = [f"Channel {ch}" for ch in info.channels]
        current = f"Channel {int(info.channel)}"
        self.updating = True
        try:
            dpg.configure_item("channel_combo", items=items, show=True)
            if current in items:
                dpg.set_value("channel_combo", current)
        finally:
            self.updating = False

    def _summary_text(self) -> str:
        record = self.record
        if record is None:
            return ""
        info = record.info
        rate = float(record.sample_rate_hz)
        if abs(rate - round(rate)) < 1e-3:
            rate_text = f"{rate:,.0f} Hz"
        else:
            rate_text = f"{rate:.6g} Hz"
        bits = [
            f"{record.n_samples:,} samples",
            rate_text,
            f"{record.duration_s:.6g} s",
            f"±{info.full_scale_volts:g} V",
            "binary128",
        ]
        if self.raw_overview is not None and len(self.raw_overview[1]):
            bits.append(f"min {float(np.min(self.raw_overview[1])):.6g} V")
            bits.append(f"max {float(np.max(self.raw_overview[1])):.6g} V")
        if self.load_seconds is not None:
            bits.append(f"loaded in {self.load_seconds:.1f} s")
        bits.append(f"channel {int(info.channel)}")
        if info.assumed_scale:
            bits.append("no sidecar; using the Razor scale (100 MS/s, offset −1, ±1 V)")
        if info.simulated:
            bits.append("simulated")
        return " · ".join(bits)

    def _refresh_summary(self) -> None:
        if dpg.does_item_exist("record_summary"):
            dpg.set_value("record_summary", self._summary_text())

    def _read_settings(self) -> TransformSettings:
        return TransformSettings(
            bell=bool(dpg.get_value("bell_enabled")),
            bell_hz=float(dpg.get_value("bell_hz")),
            bell_q=float(dpg.get_value("bell_q")),
            bell_gain_db=float(dpg.get_value("bell_gain")),
            iir=bool(dpg.get_value("iir_enabled")),
            iir_mode=str(dpg.get_value("iir_mode")),
            iir_family=str(dpg.get_value("iir_family")),
            iir_slope=int(dpg.get_value("iir_slope")),
            iir_hz=float(dpg.get_value("iir_hz")),
            hilbert=bool(dpg.get_value("hilbert_enabled")),
            sample_rate_hz=float(dpg.get_value("sample_rate")),
        )

    def _refresh_notes(self) -> None:
        if not dpg.does_item_exist("bell_note"):
            return
        try:
            settings = self._read_settings()
        except (TypeError, ValueError):
            return
        dpg.set_value(
            "bell_note",
            bell_note(settings.bell_hz, settings.bell_q, settings.bell_gain_db),
        )
        try:
            text = iir_note(
                settings.iir_family,
                settings.iir_mode,
                settings.iir_slope,
                settings.iir_hz,
            )
        except FilterError as exc:
            text = str(exc)
        dpg.set_value("iir_note", text)

    def _style_processed(self) -> None:
        if not dpg.does_item_exist("proc_series"):
            return
        envelope = bool(self.proc_is_envelope and self.processed is not None)
        dpg.configure_item("proc_series", label="Envelope" if envelope else "Filtered")
        dpg.bind_item_theme(
            "proc_series", "envelope_theme" if envelope else "filtered_theme"
        )
        if dpg.does_item_exist("show_proc"):
            dpg.configure_item(
                "show_proc",
                label="Show envelope" if envelope else "Show filtered trace",
            )
        self._sync_burst_source()

    def _commit_rate(self, rate: float, quiet: bool) -> bool:
        if self.record is None:
            return True
        if not np.isfinite(rate) or rate <= 0.0:
            self.set_status("Sample rate must be a positive number of hertz.", error=True)
            return False
        if float(self.record.sample_rate_hz) == float(rate):
            return True
        self.record.sample_rate_hz = float(rate)
        had = self.processed is not None
        self.processed = None
        self.proc_overview = None
        self.proc_is_envelope = False
        self.applied_key = None
        if had:
            gc.collect()
        self._style_processed()
        self._refresh_summary()
        self._refresh_notes()
        self._request_reset()
        if not quiet:
            self.set_status(
                "Sample rate updated. Transforms were cleared."
                if had
                else "Sample rate updated.",
                error=False,
            )
        return True

    def on_open(self, sender=None, app_data=None, user_data=None) -> None:
        if dpg.does_item_exist("file_dialog"):
            dpg.show_item("file_dialog")

    def on_file(self, sender=None, app_data=None, user_data=None) -> None:
        chosen = path_from_file_dialog(app_data)
        if chosen:
            self.open_path(chosen)

    def on_path(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        text = str(app_data or "").strip()
        if not text or text == self.opening:
            return
        if self.record is not None:
            try:
                if Path(text).expanduser().resolve() == self.record.info.path.resolve():
                    return
            except OSError:
                pass
        self.open_path(text)

    def on_channel(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating or self.record is None:
            return
        parts = str(app_data or "").split()
        try:
            channel = int(parts[-1])
        except (ValueError, IndexError):
            return
        if int(self.record.info.channel) == channel:
            return
        try:
            info = retarget(self.record.info, channel)
        except RecordError as exc:
            self.set_status(str(exc), error=True)
            self._sync_channels()
            return
        if info is self.record.info:
            return
        decision = self._consider_memory(
            info.n_samples * 18 + _CUSHION,
            self._freeing_for_load(),
            "load this record as 128-bit floats",
        )
        if decision == "no":
            self._sync_channels()
            return
        self._begin_load(info)

    def on_setting(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        self._refresh_notes()
        if self.processed is None or self.applied_key is None:
            return
        try:
            key = _settings_key(self._read_settings())
        except (TypeError, ValueError):
            return
        if key != self.applied_key:
            self.set_status("Settings changed. Apply to update the trace.", error=False)

    def on_rate(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        try:
            rate = float(app_data)
        except (TypeError, ValueError):
            self.set_status("Sample rate must be a positive number of hertz.", error=True)
            return
        self._commit_rate(rate, quiet=False)

    def on_show(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        self._redraw()

    def on_spectrogram(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        show = bool(app_data)
        if dpg.does_item_exist("spec_plot"):
            dpg.configure_item("spec_plot", show=show)
        if dpg.does_item_exist("plot_subplots"):
            if show:
                dpg.configure_item(
                    "plot_subplots", rows=2, row_ratios=(1.0, 1.0)
                )
            else:
                dpg.configure_item("plot_subplots", rows=1, row_ratios=(1.0,))

    def on_reset_view(self, sender=None, app_data=None, user_data=None) -> None:
        mode = self._display_mode()
        if mode == _VIEW_MODEL:
            self._reset_camera()
            return
        if mode == _VIEW_IMAGE:
            self._fit_burst_axes()
            return
        self._request_reset()

    def on_scale(self, sender=None, app_data=None, user_data=None) -> None:
        show_scale_chooser(float(dpg.get_global_font_scale()), self._scale_done)

    def _scale_done(self, scale: float) -> None:
        try:
            save_font_scale(scale)
        except OSError as exc:
            self.set_status(f"Could not save the font scale: {exc}", error=True)
        dpg.set_global_font_scale(float(scale))
        self.font_scale = float(scale)
        self._layout()
        bind_input_fonts()
        print(f"Font scale changed to {scale:.2f} and saved to {PHAZER_CONFIG}")

    def on_fullscreen(self, sender=None, app_data=None, user_data=None) -> None:
        dpg.toggle_viewport_fullscreen()

    def on_cancel(self, sender=None, app_data=None, user_data=None) -> None:
        if self.thread is None or not self.thread.is_alive():
            return
        self.user_cleared = False
        self._cancel_job()
        self._set_stage("Stopping")

    def on_clear(self, sender=None, app_data=None, user_data=None) -> None:
        running = (
            self.job_kind == "apply"
            and self.thread is not None
            and self.thread.is_alive()
        )
        had = self.processed is not None or self.proc_overview is not None
        if not had and not running:
            self.set_status("No transform to clear.", error=False)
            return
        self.processed = None
        self.proc_overview = None
        self.proc_is_envelope = False
        self.applied_key = None
        if had:
            gc.collect()
        if self.stack_uses_filtered:
            self._drop_stack()
        self._style_processed()
        self._redraw()
        self._arm_y_fit()
        if running:
            self.user_cleared = True
            self._cancel_job()
            self._set_stage("Stopping")
        else:
            self.set_status("Transforms cleared.", error=False)

    def on_apply(self, sender=None, app_data=None, user_data=None) -> None:
        if self.record is None:
            self.set_status("Open a bulk file first.", error=True)
            return
        if self.thread is not None and self.thread.is_alive():
            return
        try:
            rate = float(dpg.get_value("sample_rate"))
        except (TypeError, ValueError):
            self.set_status("Sample rate must be a positive number of hertz.", error=True)
            return
        if not self._commit_rate(rate, quiet=True):
            return
        try:
            settings = self._read_settings()
            plan_transforms(settings)
        except FilterError as exc:
            self.set_status(str(exc), error=True)
            return
        except (TypeError, ValueError):
            self.set_status("Filter settings must be finite numbers.", error=True)
            return
        freeing = 0 if self.processed is None else int(self.processed.nbytes)
        decision = self._consider_memory(
            int(self.record.volts.nbytes) + _CUSHION,
            freeing,
            "keep a filtered copy of this record",
        )
        if decision == "no":
            return
        key = _settings_key(settings)
        self._cancel_job()
        self.generation += 1
        generation = self.generation
        state = RunState()
        self.run_state = state
        self.job_kind = "apply"
        self.user_cleared = False
        volts = self.record.volts
        self.processed = None
        self.proc_overview = None
        self.proc_is_envelope = False
        if self.stack_uses_filtered:
            self._drop_stack()
        self._style_processed()
        self._set_stage("Applying")
        self.thread = threading.Thread(
            target=self._apply_worker,
            args=(volts, settings, key, generation, state),
            name="phazer-apply",
            daemon=True,
        )
        self.thread.start()
        self._sync_buttons()

    def _apply_worker(self, volts, settings, key, generation, state) -> None:
        try:
            gc.collect()
            state.throw_if_cancelled()
            started = time.perf_counter()
            out, envelope = apply_transforms(volts, settings, state, stage=self._set_stage)
            state.throw_if_cancelled()
            self._set_stage("Building overview")
            index, y = decimate(out, PLOT_MAX)
            state.throw_if_cancelled()
            elapsed = time.perf_counter() - started
            self._post(
                generation,
                ("apply", out, envelope, index, y, key, elapsed),
            )
        except Cancelled:
            self._post(generation, ("cancel", None))
        except MemoryError:
            self._post(
                generation,
                ("user", "Not enough memory to keep a second 128-bit copy of this record."),
            )
        except (RecordError, FilterError, OSError) as exc:
            self._post(generation, ("user", str(exc)))
        except Exception as exc:
            traceback.print_exc()
            self._post(generation, ("error", exc))

    def _install_apply(self, array, envelope, index, volts, key, elapsed: float) -> None:
        self.processed = array
        self.proc_is_envelope = bool(envelope)
        self.proc_overview = (index, volts)
        self.applied_key = key
        self.tight = False
        self._style_processed()
        self._redraw()
        self._arm_y_fit()
        kind = "envelope" if envelope else "filtered trace"
        try:
            current = _settings_key(self._read_settings())
        except (TypeError, ValueError):
            current = key
        if current != key:
            self.set_status(
                f"Applied in {elapsed:.1f} s, then the settings changed. "
                "Apply to update the trace.",
                error=False,
            )
        else:
            self.set_status(
                f"Applied in {elapsed:.1f} s. The {kind} is on the interferogram.",
                error=False,
            )
        print(f"Applied in {elapsed:.2f} s ({kind})")

    def _hide_series(self) -> None:
        for tag in ("raw_series", "proc_series"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, show=False)

    def _shown(self, tag: str) -> bool:
        if not dpg.does_item_exist(tag):
            return False
        return bool(dpg.get_value(tag))

    def _full_limits(self) -> tuple[float, float, float, float]:
        record = self.record
        if record is None or record.n_samples <= 0:
            return 0.0, 1.0, -1.0, 1.0
        rate = float(record.sample_rate_hz)
        if not np.isfinite(rate) or rate <= 0.0:
            rate = 1.0
        x0 = -0.5 / rate
        x1 = (record.n_samples - 0.5) / rate
        if x1 <= x0:
            x1 = x0 + 1.0 / rate
        chunks = []
        if self.raw_overview is not None:
            chunks.append(self.raw_overview[1])
        if self._shown("show_proc") and self.proc_overview is not None:
            chunks.append(self.proc_overview[1])
        y = _padded_y(chunks) or (-1.0, 1.0)
        return x0, x1, y[0], y[1]

    def _request_reset(self) -> None:
        if self.record is None:
            return
        self._y_frames = 0
        self._y_unlock = False
        limits = self._full_limits()
        self._limits = limits
        self._force_frames = 3
        self._unlock = False
        self._view_key = (limits[0], limits[1])
        self._view_precise = False
        self._view_stamp = time.monotonic()
        self._push_limits()
        self._draw(limits[0], limits[1], precise=False)

    def _push_limits(self) -> None:
        if self._limits is None:
            return
        x0, x1, y0, y1 = self._limits
        if dpg.does_item_exist("x_axis"):
            dpg.set_axis_limits("x_axis", x0, x1)
        if dpg.does_item_exist("y_axis"):
            dpg.set_axis_limits("y_axis", y0, y1)

    def _arm_y_fit(self) -> None:
        if self._last_y is None:
            return
        self._y_limits = self._last_y
        self._y_frames = 3
        self._y_unlock = False
        if dpg.does_item_exist("y_axis"):
            dpg.set_axis_limits("y_axis", self._y_limits[0], self._y_limits[1])

    def _process_axes(self) -> None:
        if self._burst_fit > 0:
            self._push_burst_axes()
            self._burst_fit -= 1
            if self._burst_fit == 0:
                if dpg.does_item_exist("burst_x"):
                    dpg.set_axis_limits_auto("burst_x")
                if dpg.does_item_exist("burst_y"):
                    dpg.set_axis_limits_auto("burst_y")
        # Dear PyGui drops set_axis_limits if they are unlocked before a frame
        # draws them. Hold the reset for a few frames, then give control back.
        if self._force_frames > 0:
            self._push_limits()
            if self._limits is not None:
                self._draw(self._limits[0], self._limits[1], precise=False)
            self._force_frames -= 1
            if self._force_frames == 0:
                self._unlock = True
            return
        if self._unlock:
            self._unlock = False
            if dpg.does_item_exist("x_axis"):
                dpg.set_axis_limits_auto("x_axis")
            if dpg.does_item_exist("y_axis"):
                dpg.set_axis_limits_auto("y_axis")
            self._view_precise = False
            self._view_stamp = time.monotonic()
            self._y_frames = 0
            self._y_unlock = False
        if self._y_frames > 0 and self._y_limits is not None:
            if dpg.does_item_exist("y_axis"):
                dpg.set_axis_limits("y_axis", self._y_limits[0], self._y_limits[1])
            self._y_frames -= 1
            if self._y_frames == 0:
                self._y_unlock = True
            self._refresh_view()
            return
        if self._y_unlock:
            self._y_unlock = False
            if dpg.does_item_exist("y_axis"):
                dpg.set_axis_limits_auto("y_axis")
        self._refresh_view()

    def _current_x(self) -> tuple[float, float] | None:
        if not dpg.does_item_exist("x_axis"):
            return None
        try:
            lo, hi = dpg.get_axis_limits("x_axis")
        except Exception:
            return None
        lo = float(lo)
        hi = float(hi)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return None
        return lo, hi

    def _x_epsilon(self, t0: float, t1: float) -> float:
        span = abs(t1 - t0)
        rate = 1.0
        if self.record is not None and self.record.sample_rate_hz > 0:
            rate = float(self.record.sample_rate_hz)
        return max(0.25 / rate, span * 1e-6)

    def _refresh_view(self) -> None:
        if self.record is None:
            return
        got = self._current_x()
        if got is None:
            return
        t0, t1 = got
        epsilon = self._x_epsilon(t0, t1)
        moved = (
            self._view_key is None
            or abs(self._view_key[0] - t0) > epsilon
            or abs(self._view_key[1] - t1) > epsilon
        )
        if moved:
            # While the axis is moving, draw the cached overview immediately.
            # A precise pass waits until the view has settled.
            self._view_key = (t0, t1)
            self._view_stamp = time.monotonic()
            self._view_precise = False
            self._draw(t0, t1, precise=False)
            return
        if self._view_precise:
            return
        if time.monotonic() - self._view_stamp < _LOD_DELAY_S:
            return
        self._view_precise = True
        self._draw(t0, t1, precise=True)

    def _redraw(self) -> None:
        if self.record is None:
            self._hide_series()
            return
        if self._force_frames > 0 and self._limits is not None:
            self._draw(self._limits[0], self._limits[1], precise=False)
            return
        got = self._current_x()
        if got is None and self._limits is not None:
            got = (self._limits[0], self._limits[1])
        if got is None:
            return
        self._draw(got[0], got[1], precise=False)
        self._view_key = got
        self._view_precise = False
        self._view_stamp = time.monotonic()

    def _window_xy(self, overview, volts, a: int, b: int, precise: bool, rate: float):
        if precise and volts is not None and b > a:
            index, y = decimate(volts[a:b], PLOT_MAX, offset=a)
            if index.size == 0:
                return None
            return index / rate, y
        if overview is None:
            return None
        xs, ys = slice_overview(overview[0], overview[1], a, b)
        if xs.size == 0:
            return None
        return xs / rate, ys

    def _draw(self, t0: float, t1: float, precise: bool) -> None:
        record = self.record
        if record is None or not dpg.does_item_exist("raw_series"):
            return
        if t1 < t0:
            t0, t1 = t1, t0
        rate = float(record.sample_rate_hz)
        if not np.isfinite(rate) or rate <= 0.0:
            rate = 1.0
        n = int(record.n_samples)
        i0, i1 = window_indices(t0, t1, n, rate)
        span = max(0, i1 - i0)
        pad = max(1, int(round(span * 0.02))) if span else 0
        a = max(0, i0 - pad)
        b = min(n, i1 + pad)
        use_precise = precise and 0 < (b - a) <= INLINE_MAX + INLINE_MAX // 10
        show_raw = self._shown("show_raw") and self.raw_overview is not None
        show_proc = self._shown("show_proc") and self.proc_overview is not None
        raw = self._window_xy(
            self.raw_overview, record.volts, a, b, use_precise and show_raw, rate
        )
        proc = self._window_xy(
            self.proc_overview,
            self.processed,
            a,
            b,
            use_precise and show_proc,
            rate,
        )
        raw_y = self._publish("raw_series", raw, show_raw)
        proc_y = self._publish("proc_series", proc, show_proc)
        shown = []
        if show_raw and raw_y is not None:
            shown.append(raw_y)
        if show_proc and proc_y is not None:
            shown.append(proc_y)
        fitted = _padded_y(shown)
        if fitted is not None:
            self._last_y = fitted

    def _publish(self, tag: str, xy, show: bool):
        if not dpg.does_item_exist(tag):
            return None
        if not show or xy is None:
            dpg.configure_item(tag, show=False)
            return None
        x, y = xy
        if len(x) == 0:
            dpg.configure_item(tag, show=False)
            return None
        dpg.set_value(tag, _xy(x, y))
        dpg.configure_item(tag, show=True)
        return y

    def _display_mode(self) -> str:
        if not dpg.does_item_exist("display_mode"):
            return _VIEW_RECORD
        return str(dpg.get_value("display_mode") or _VIEW_RECORD)

    def _apply_display(self) -> None:
        mode = self._display_mode()
        record = mode == _VIEW_RECORD
        image = mode == _VIEW_IMAGE
        model = mode == _VIEW_MODEL
        if dpg.does_item_exist("record_view"):
            dpg.configure_item("record_view", show=record)
        if dpg.does_item_exist("burst_image_view"):
            dpg.configure_item("burst_image_view", show=image)
        if dpg.does_item_exist("burst_model_view"):
            dpg.configure_item("burst_model_view", show=model)
        if image or model:
            self._layout_burst_view()

    def _layout_burst_view(self) -> None:
        if not dpg.does_item_exist("plot_child"):
            return
        image = (
            dpg.does_item_exist("burst_image_view")
            and dpg.is_item_shown("burst_image_view")
        )
        model = (
            dpg.does_item_exist("burst_model_view")
            and dpg.is_item_shown("burst_model_view")
        )
        if not image and not model:
            return
        size = dpg.get_item_rect_size("plot_child")
        width = max(10, int(size[0] or 0))
        height = max(10, int(size[1] or 0))
        if width < 20 or height < 20:
            return
        if image and dpg.does_item_exist("burst_plot"):
            dpg.configure_item("burst_plot", width=-1, height=height)
        if model and dpg.does_item_exist("burst_draw"):
            dpg.configure_item("burst_draw", width=width, height=height)
            self._apply_camera()

    def _refresh_burst_note(self) -> None:
        if not dpg.does_item_exist("burst_note"):
            return
        try:
            width = int(dpg.get_value("burst_width"))
            bucket = int(dpg.get_value("burst_bucket"))
            blocks = int(dpg.get_value("burst_blocks"))
        except (TypeError, ValueError):
            return
        dpg.set_value(
            "burst_note",
            f"{width:,} samples, {blocks:,} blocks of {bucket:,}. "
            "One row per burst. The model stacks those slices on the "
            "horizontal axis. Drag to turn it, right-drag to pan, wheel to zoom.",
        )

    def _sync_burst_source(self) -> None:
        if not dpg.does_item_exist("burst_filtered"):
            return
        have = self.processed is not None
        dpg.configure_item("burst_filtered", show=have, enabled=have)
        if not have:
            self._assign("burst_filtered", False)

    def _drop_stack(self) -> None:
        self.stack = None
        self.stack_uses_filtered = False
        self._heat_reduced = False
        self._model_reduced = False
        self._heat_rows = 0
        self._clear_model()
        if dpg.does_item_exist("burst_heat"):
            dpg.configure_item(
                "burst_heat",
                rows=1,
                cols=1,
                bounds_min=(0.0, 0.0),
                bounds_max=(1.0, 1.0),
            )
            # A heat series stores its samples as one channel: a list of lists.
            dpg.set_value("burst_heat", [[0.0]])
        if self._display_mode() != _VIEW_RECORD:
            self._assign("display_mode", _VIEW_RECORD)
            self._apply_display()

    def _clear_model(self) -> None:
        if dpg.does_item_exist("burst_node"):
            dpg.delete_item("burst_node", children_only=True)

    def on_display(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        self._apply_display()
        if (
            self._display_mode() != _VIEW_RECORD
            and self.stack is None
            and self.record is not None
        ):
            self.set_status("Show stack to build the center bursts.", error=False)

    def on_burst_param(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating:
            return
        try:
            width = int(dpg.get_value("burst_width"))
            bucket = int(dpg.get_value("burst_bucket"))
            blocks = int(dpg.get_value("burst_blocks"))
        except (TypeError, ValueError):
            self.set_status(
                "Center width, bucket, and colored blocks must be whole numbers.",
                error=True,
            )
            return
        width, bucket, blocks = snap_stack_shape(
            width, bucket, blocks, str(user_data or "blocks")
        )
        self.updating = True
        try:
            dpg.set_value("burst_width", width)
            dpg.set_value("burst_bucket", bucket)
            dpg.set_value("burst_blocks", blocks)
        finally:
            self.updating = False
        self._refresh_burst_note()
        if self.stack is None:
            return
        if (
            width != int(self.stack.width)
            or bucket != int(self.stack.bucket)
            or blocks != int(self.stack.blocks)
        ):
            self.set_status("Stack settings changed. Show stack to update.", error=False)

    def on_burst_source(self, sender=None, app_data=None, user_data=None) -> None:
        if self.updating or self.stack is None:
            return
        filtered = bool(app_data) and self.processed is not None
        if filtered != self.stack_uses_filtered:
            self.set_status("Stack source changed. Show stack to update.", error=False)

    def on_show_stack(self, sender=None, app_data=None, user_data=None) -> None:
        if self.record is None:
            self.set_status("Open a bulk file first.", error=True)
            return
        if self.thread is not None and self.thread.is_alive():
            return
        try:
            width = int(dpg.get_value("burst_width"))
            bucket = int(dpg.get_value("burst_bucket"))
            blocks = int(dpg.get_value("burst_blocks"))
        except (TypeError, ValueError):
            self.set_status(
                "Center width, bucket, and colored blocks must be whole numbers.",
                error=True,
            )
            return
        width, bucket, blocks = snap_stack_shape(width, bucket, blocks, "blocks")
        self.updating = True
        try:
            dpg.set_value("burst_width", width)
            dpg.set_value("burst_bucket", bucket)
            dpg.set_value("burst_blocks", blocks)
        finally:
            self.updating = False
        self._refresh_burst_note()
        filtered = bool(dpg.get_value("burst_filtered")) and self.processed is not None
        samples = self.processed if filtered else self.record.volts
        self._cancel_job()
        self.generation += 1
        generation = self.generation
        state = RunState()
        self.run_state = state
        self.job_kind = "stack"
        self._set_stage("Finding center bursts")
        self.thread = threading.Thread(
            target=self._stack_worker,
            args=(samples, width, bucket, blocks, filtered, generation, state),
            name="phazer-stack",
            daemon=True,
        )
        self.thread.start()
        self._sync_buttons()

    def _stack_worker(self, samples, width, bucket, blocks, filtered, generation, state) -> None:
        try:
            started = time.perf_counter()
            stack = stack_center_bursts(
                samples,
                width=width,
                bucket=bucket,
                blocks=blocks,
                state=state,
                stage=self._set_stage,
            )
            elapsed = time.perf_counter() - started
            self._post(generation, ("stack", stack, bool(filtered), elapsed))
        except Cancelled:
            self._post(generation, ("cancel", None))
        except BurstError as exc:
            self._post(generation, ("user", str(exc)))
        except MemoryError:
            self._post(
                generation,
                ("user", "Not enough memory to stack the center bursts."),
            )
        except Exception as exc:
            traceback.print_exc()
            self._post(generation, ("error", exc))

    def _install_stack(self, stack, filtered: bool, elapsed: float) -> None:
        self.stack = stack
        self.stack_uses_filtered = bool(filtered)
        self._publish_heat()
        self._publish_model()
        if self._display_mode() == _VIEW_RECORD:
            self._assign("display_mode", _VIEW_IMAGE)
        self._apply_display()
        self._fit_burst_axes()
        self._reset_camera()
        text = self._stack_status(elapsed)
        self.set_status(text, error=False)
        print(text)

    def _stack_status(self, elapsed: float) -> str:
        stack = self.stack
        if stack is None:
            return ""
        count = int(stack.image.shape[0])
        rate = 0.0 if self.record is None else float(self.record.sample_rate_hz)
        if stack.period_samples and rate > 0.0:
            gap = f"every {stack.period_samples / rate * 1e3:.4g} ms"
        else:
            gap = "spacing not estimated"
        source = "filtered trace" if self.stack_uses_filtered else "raw record"
        return (
            f"{count} center bursts, {gap}, from the {source}. "
            f"Window {stack.width:,} samples "
            f"({stack.blocks:,} × {stack.bucket:,}) in {elapsed:.1f} s."
        )

    def _publish_heat(self) -> None:
        stack = self.stack
        if stack is None or not dpg.does_item_exist("burst_heat"):
            return
        grid, self._heat_reduced = pool_image(stack.image, _HEAT_CELLS)
        rows, cols = int(grid.shape[0]), int(grid.shape[1])
        self._heat_rows = rows
        limit = float(stack.color_limit)
        dpg.configure_item(
            "burst_heat",
            rows=rows,
            cols=cols,
            scale_min=-limit,
            scale_max=limit,
            bounds_min=(-stack.width / 2.0, -0.5),
            bounds_max=(stack.width / 2.0, rows - 0.5),
        )
        # ImPlot paints the first row at the top of the bounds. Reverse the
        # rows so the y axis is the burst index, with burst 0 at y = 0.
        shown = np.ascontiguousarray(grid[::-1], dtype=np.float64).ravel()
        # Dear PyGui rejects a bare list or a bare array here. One channel,
        # holding the row-major samples, is the value it keeps.
        dpg.set_value("burst_heat", [shown])
        label = "Center bursts"
        if self._heat_reduced:
            label = f"Center bursts (shown as {rows} × {cols})"
        if dpg.does_item_exist("burst_plot"):
            dpg.configure_item("burst_plot", label=label)

    def _fit_burst_axes(self) -> None:
        if self.stack is None:
            return
        self._burst_fit = 3
        self._push_burst_axes()

    def _push_burst_axes(self) -> None:
        stack = self.stack
        if stack is None:
            return
        rows = int(self._heat_rows or stack.image.shape[0])
        half = float(stack.width) / 2.0
        if dpg.does_item_exist("burst_x"):
            dpg.set_axis_limits("burst_x", -half, half)
        if dpg.does_item_exist("burst_y"):
            dpg.set_axis_limits("burst_y", -0.5, max(0.5, rows - 0.5))

    def _publish_model(self) -> None:
        self._clear_model()
        stack = self.stack
        if stack is None or not dpg.does_item_exist("burst_node"):
            return
        grid, self._model_reduced = pool_image(stack.image, MAX_VIEW_CELLS)
        x, z, y = scene_axes(grid, stack.color_limit)
        colors = sample_colors(grid, stack.color_limit)
        rows, cols = int(grid.shape[0]), int(grid.shape[1])
        parent = "burst_node"
        for i in range(rows):
            xi = float(x[i])
            if cols < 2:
                dpg.draw_line(
                    (xi, 0.0, 0.0),
                    (xi, float(y[i, 0]), 0.0),
                    parent=parent,
                    color=[230, 232, 236, 255],
                    thickness=2.0,
                )
                continue
            crest = [(xi, float(y[i, j]), float(z[j])) for j in range(cols)]
            base = [(xi, 0.0, float(z[j])) for j in range(cols)]
            for j in range(cols - 1):
                fill = [
                    int((int(colors[i, j, k]) + int(colors[i, j + 1, k])) // 2)
                    for k in range(3)
                ]
                fill.append(255)
                dpg.draw_triangle(
                    base[j],
                    crest[j],
                    crest[j + 1],
                    parent=parent,
                    fill=fill,
                    color=fill,
                    thickness=0,
                )
                dpg.draw_triangle(
                    base[j],
                    crest[j + 1],
                    base[j + 1],
                    parent=parent,
                    fill=fill,
                    color=fill,
                    thickness=0,
                )
            dpg.draw_polyline(
                crest, parent=parent, color=[230, 232, 236, 230], thickness=1.15
            )
            dpg.draw_polyline(
                base, parent=parent, color=[140, 144, 152, 160], thickness=1.0
            )

    def _reset_camera(self) -> None:
        self._yaw = 1.08
        self._pitch = -0.31
        self._dist = 4.4
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._apply_camera()

    def _apply_camera(self) -> None:
        if not dpg.does_item_exist("burst_node") or not dpg.does_item_exist("burst_draw"):
            return
        config = dpg.get_item_configuration("burst_draw")
        width = max(10, int(config.get("width") or 10))
        height = max(10, int(config.get("height") or 10))
        if dpg.does_item_exist("burst_layer"):
            dpg.set_clip_space("burst_layer", 0, 0, width, height, -1.0, 1.0)
        proj = dpg.create_perspective_matrix(0.70, float(width) / float(height), 0.05, 80.0)
        view = dpg.create_fps_matrix([0.0, 0.12, float(self._dist)], 0.0, 0.0)
        rot = dpg.create_rotation_matrix(float(self._yaw), [0.0, 1.0, 0.0])
        rot = rot * dpg.create_rotation_matrix(float(self._pitch), [1.0, 0.0, 0.0])
        trans = dpg.create_translation_matrix(
            [float(self._pan_x), float(self._pan_y), 0.0]
        )
        dpg.apply_transform("burst_node", proj * view * trans * rot)

    def _model_hovered(self) -> bool:
        if (
            not dpg.does_item_exist("burst_model_view")
            or not dpg.is_item_shown("burst_model_view")
            or not dpg.does_item_exist("burst_draw")
        ):
            return False
        return bool(dpg.is_item_hovered("burst_draw"))

    def on_model_press(self, sender=None, app_data=None, user_data=None) -> None:
        if not self._model_hovered():
            return
        if user_data == "pan":
            self._pan_drag = True
        else:
            self._orbit = True

    def on_model_release(self, sender=None, app_data=None, user_data=None) -> None:
        self._orbit = False
        self._pan_drag = False

    def on_model_orbit(self, sender=None, app_data=None, user_data=None) -> None:
        if not self._orbit or not isinstance(app_data, (list, tuple)) or len(app_data) < 3:
            return
        self._yaw += float(app_data[1]) * 0.007
        self._pitch = float(np.clip(self._pitch - float(app_data[2]) * 0.005, -1.2, 1.2))
        self._apply_camera()

    def on_model_pan(self, sender=None, app_data=None, user_data=None) -> None:
        if not self._pan_drag or not isinstance(app_data, (list, tuple)) or len(app_data) < 3:
            return
        scale = 0.0022 * float(self._dist)
        self._pan_x += float(app_data[1]) * scale
        self._pan_y -= float(app_data[2]) * scale
        self._apply_camera()

    def on_model_zoom(self, sender=None, app_data=None, user_data=None) -> None:
        if not self._model_hovered():
            return
        if isinstance(app_data, (list, tuple)):
            delta = float(app_data[-1]) if app_data else 0.0
        else:
            delta = float(app_data)
        if delta == 0.0:
            return
        factor = 0.9 if delta > 0.0 else 1.1
        self._dist = float(np.clip(self._dist * factor, 1.6, 18.0))
        self._apply_camera()

    def on_export(self, sender=None, app_data=None, user_data=None) -> None:
        if self.stack is None:
            self.set_status("Show stack before exporting the model.", error=True)
            return
        folder = Path.home() / "Desktop"
        if self.record is not None:
            folder = self.record.info.path.parent
        if dpg.does_item_exist("export_dialog"):
            dpg.configure_item(
                "export_dialog",
                default_path=str(folder if folder.is_dir() else Path.home()),
                default_filename="center_bursts.glb",
            )
            dpg.show_item("export_dialog")

    def on_export_file(self, sender=None, app_data=None, user_data=None) -> None:
        if self.stack is None:
            return
        chosen = path_from_file_dialog(app_data)
        if not chosen:
            return
        dest = Path(chosen)
        if dest.suffix.lower() != ".glb":
            dest = dest.with_suffix(".glb")
        rate = 1.0 if self.record is None else float(self.record.sample_rate_hz)
        try:
            path, vertices, reduced = write_glb(dest, self.stack, rate)
        except OSError as exc:
            self.set_status(f"Could not export the model: {exc}", error=True)
            return
        note = " The mesh was reduced so the file stays openable." if reduced else ""
        self.set_status(f"Exported {vertices:,} vertices to {path}.{note}", error=False)
        print(f"Exported {path} ({vertices} vertices)")


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        startup: Path | None = Path(args[0]).expanduser()
    else:
        candidate = Path.home() / "Desktop" / "uv_4s_9th_2.bin"
        startup = candidate if candidate.is_file() else None
    PhazerApp(startup).run()

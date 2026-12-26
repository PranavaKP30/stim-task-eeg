import sys
import os
import re
import glob
import json
import math
import time
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QFormLayout, QLineEdit, QComboBox, QPushButton,
    QSizePolicy, QScrollArea, QTabWidget, QRadioButton, QButtonGroup,
    QMessageBox, QListWidget, QListWidgetItem, QLabel, QCheckBox,
    QSpinBox, QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
    QSplitter
)
from PyQt5.QtNetwork import QLocalSocket
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QColor
import pyqtgraph as pg


def send_to_socket(path, data: dict):
    sock = QLocalSocket()
    sock.connectToServer(path)
    if sock.waitForConnected(1000):
        sock.write(json.dumps(data).encode())
        sock.waitForBytesWritten(1000)
        sock.disconnectFromServer()
    else:
        print(f"[gui] could not connect to {path}")


def send_and_receive(path, data: dict, timeout_ms=2000):
    # unlike send_to_socket, keeps the connection open to read a JSON
    # response back -- used by the Probing tab, which needs the plugin's
    # live block/connection state rather than firing a one-way command
    sock = QLocalSocket()
    sock.connectToServer(path)
    if not sock.waitForConnected(1000):
        print(f"[gui] could not connect to {path}")
        return None
    sock.write(json.dumps(data).encode())
    sock.waitForBytesWritten(1000)
    if not sock.waitForReadyRead(timeout_ms):
        print(f"[gui] no response from {path}")
        sock.disconnectFromServer()
        return None
    raw = bytes(sock.readAll())
    sock.disconnectFromServer()
    try:
        return json.loads(raw.decode())
    except json.JSONDecodeError as e:
        print(f"[gui] invalid response from {path}: {e}")
        return None


class WaveformPreview(QWidget):

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        pg.setConfigOptions(antialias=False)

        self.plot_widget = pg.PlotWidget(background="#1e1e1e")
        self.plot_widget.setLabel("left", "Task Gen", color="#cccccc")
        self.plot_widget.getAxis("left").setTextPen("#cccccc")
        self.plot_widget.getAxis("bottom").setTextPen("#cccccc")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setDownsampling(auto=True, mode="peak")
        self.plot_widget.setClipToView(True)
        layout.addWidget(self.plot_widget, 2)

        pen = pg.mkPen("#4fc3f7", width=2)
        self.curve1 = self.plot_widget.plot([], [], pen=pen)

        self.message = pg.TextItem(color="#888888", anchor=(0.5, 0.5))
        self.plot_widget.addItem(self.message)
        self.message.hide()

        self.playhead = pg.InfiniteLine(pos=0, angle=90,
                                        pen=pg.mkPen("#ff5252", width=2))
        self.plot_widget.addItem(self.playhead)
        self.playhead.hide()

        # one panel per stim type, each only shown while that stim is
        # enabled (see MainWindow's checkable Stimulation groups / set_data's
        # sub_data argument). TI's panel shows just the sum of its two waves
        # for now (see _compute_waveform) -- not the two individual Output
        # 0/1 curves, even though they're physically separate electrode
        # pairs that don't actually sum until reaching tissue.
        self._sub_plots = {}
        self._sub_curves = {}
        self._sub_playheads = {}
        for key, label, color in (
            ("tacs", "AM/tACS", "#ffb74d"),
            ("ti", "Summed TI", "#2196f3"),
            ("sum_sin", "Sum of Sines", "#ab47bc"),
            ("tms", "TMS", "#66bb6a"),
        ):
            plot = pg.PlotWidget(background="#1e1e1e")
            plot.setLabel("bottom", "time (s)", color="#cccccc")
            plot.setLabel("left", label, color="#cccccc")
            plot.getAxis("left").setTextPen("#cccccc")
            plot.getAxis("bottom").setTextPen("#cccccc")
            if key == "ti":
                # the two TI channels are physically separate electrode
                # pairs that are each output as-is -- they don't actually
                # sum until they interfere in tissue, so this curve is for
                # visualization only, not what's literally sent out.
                plot.setTitle("individual channels are output separately, not summed -- this is for visualization only",
                               color="#ffb74d", size="9pt")
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.setXLink(self.plot_widget)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            layout.addWidget(plot, 1)

            self._sub_curves[key] = plot.plot([], [], pen=pg.mkPen(color, width=2))

            playhead = pg.InfiniteLine(pos=0, angle=90,
                                        pen=pg.mkPen("#ff5252", width=2))
            plot.addItem(playhead)
            playhead.hide()

            self._sub_plots[key] = plot
            self._sub_playheads[key] = playhead

    def set_playhead(self, x):
        self.playhead.setPos(x)
        self.playhead.show()
        for playhead in self._sub_playheads.values():
            playhead.setPos(x)
            playhead.show()

    def hide_playhead(self):
        self.playhead.hide()
        for playhead in self._sub_playheads.values():
            playhead.hide()

    def set_data(self, xs, ys, y_range=None, error=None, sub_data=None):
        # sub_data: {key: (xs_sub, ys_sub, visible)} for "tacs"/"ti"/"tms" --
        # "ti" is just its two waves' sum for now (see
        # MainWindow._compute_waveform), same single-curve shape as the rest.
        sub_data = sub_data or {}
        for key, plot in self._sub_plots.items():
            entry = sub_data.get(key)
            plot.setVisible(bool(entry[-1]) if entry is not None else False)

        if error or len(xs) == 0:
            self.curve1.setData([], [])
            for curve in self._sub_curves.values():
                curve.setData([], [])
            self.message.setText(error or "Enter valid parameters to preview waveform")
            view_range = self.plot_widget.viewRange()
            self.message.setPos(sum(view_range[0]) / 2, sum(view_range[1]) / 2)
            self.message.show()
            self.hide_playhead()
            return

        self.message.hide()
        self.curve1.setData(xs, ys)
        for key, curve in self._sub_curves.items():
            xs_sub, ys_sub, visible = sub_data.get(key, (None, None, False))
            if not visible:
                curve.setData([], [])
                continue
            curve.setData(xs_sub if xs_sub is not None else xs,
                          ys_sub if ys_sub is not None else [])
            self._sub_plots[key].enableAutoRange(axis="y")

        self.plot_widget.setXRange(xs[0], xs[-1], padding=0.02)
        if y_range is not None:
            self.plot_widget.setYRange(*y_range, padding=0)
        else:
            self.plot_widget.enableAutoRange(axis="y")


PLAYHEAD_INTERVAL_MS = 50

# Two separate per-trial matrices, each a list of (wire/preset key, header
# label, per-row default text, python type, cell kind) columns, both sized
# by the same top-level Number of Trials spin box. "kind" picks the per-cell
# widget: "mode" is a dropdown, "checkbox" is a checkbox, "text" is a plain
# editable cell. Column keys match the comma-joined-sequence fields the
# task-gen plugin expects over its socket (see plugins/task-gen/widget.cpp
# onDataReceived on the dev branch) -- one column per SeqParam entry there.

# Task Generator's own per-trial parameters.
TASK_SEQ_COLUMNS = [
    ("mode", "Mode", "0", int, "mode"),
    ("freq", "Freq (Hz)", "0.4", float, "text"),
    ("amplitude", "Amplitude (0-1)", "0.10", float, "text"),
    ("dc_offset", "DC Offset (0-1)", "0.15", float, "text"),
    ("ramp_trigger", "Ramp Trigger", "0", int, "checkbox"),
    ("isi_len", "ISI Length (s)", "16", int, "text"),
    ("if_len", "IF Length (s)", "2", int, "text"),
    ("ff_len", "FF Length (s)", "2", int, "text"),
    ("task_len", "Task Length (s)", "10", int, "text"),
    # continuous now (see deltaISISamples in plugins/task-gen/widget.cpp) --
    # any real degree value, not just 0/90/180
    ("phase_shifts", "Phase Shift (deg)", "0", float, "text"),
]
MODE_COL, FREQ_COL, AMP_COL, DC_COL, RAMP_COL, ISI_COL, IF_COL, FF_COL, TASK_COL, PHASE_COL = range(len(TASK_SEQ_COLUMNS))

# TMS trigger's own per-trial matrix, separate from the Task Generator one
# above (see buildTTLArray in plugins/task-gen/widget.cpp): offset is
# seconds from *this trial's own* ISI+IF boundary (task onset) -- 0 fires
# exactly at task onset -- so timing always tracks that trial's own lengths
# instead of one global trigger time that drifted out of sync whenever
# lengths varied per trial.
TMS_SEQ_COLUMNS = [
    ("ttl_trigger_offset", "TTL Trigger Offset (s)", "0", float, "text"),
    ("ttl_enabled", "TTL Enabled", "1", int, "checkbox"),
]
TTL_OFFSET_COL, TTL_ENABLED_COL = range(len(TMS_SEQ_COLUMNS))

MODE_OPTIONS = [
    ("Sinusoidal", 0),
    ("Square Wave", 1),
    ("Triangle Wave", 2),
    ("Flat Line", 3),
]

# Stim modality (see TACS_MODE/TI_MODE_0/TI_MODE_1 in plugins/task-gen/widget.hpp
# -- GeneratorAM::set_output in gen_AM.cpp and GeneratorTI::set_output in
# gen_ti.cpp are now identical state machines): picks which of Carrier
# Freq/Phase, Beat Freq/Phase, Baseline, and FM Deviation are actually used
# by the output. Shared by tACS and each independently-configurable TI wave.
TACS_MODE_OPTIONS = [
    ("tACS", 0),
    ("AM-tACS", 1),
    ("FM-tACS", 2),
    ("tDCS", 3),
]
TI_MODE_OPTIONS = [
    ("TI", 0),
    ("AM-TI", 1),
    ("FM-TI", 2),
    ("DC baseline", 3),
]
# Sum of Sines: two fully independent tACS-style generators (same state
# machine, wired to their own SUM_SIN_*_0/1 plugin parameters) summed
# together into their own dedicated output channel -- unlike TI's panel, this
# sum is the actual real output, not a debug/visualization-only curve (see
# GeneratorAM sumSinWave0/sumSinWave1 in plugins/task-gen/widget.cpp/hpp).
# Field labels reuse TI_MODE_LABELS below since the wiring is identical (no
# FM carrier/modulation swap, unlike tACS).
SUM_SIN_MODE_OPTIONS = [
    ("Plain", 0),
    ("AM", 1),
    ("FM", 2),
    ("DC baseline", 3),
]
MODALITY_MODE_FIELDS = {
    0: {"freq_b", "phi_b", "baseline", "amplitude"},                              # tACS/TI
    1: {"freq_c", "phi_c", "freq_b", "phi_b", "baseline", "amplitude"},           # AM-tACS/AM-TI
    2: {"freq_c", "phi_c", "freq_b", "phi_b", "fm_deviation", "baseline", "amplitude"},  # FM-tACS/FM-TI
    3: {"baseline"},                                                              # tDCS/DC baseline
}

# Waveform shape of the modality's own carrier/stimulation cycle -- fully
# decoupled from the Task Generator matrix's per-trial Mode column now (see
# TACS_SHAPE/TI_SHAPE_0/TI_SHAPE_1 in plugins/task-gen/widget.hpp): tES/TI no
# longer inherit trial 0's shape, they each have their own.
SHAPE_OPTIONS = [
    ("Sine", 0),
    ("Square", 1),
    ("Triangle", 2),
]

# Row labels for the freq_c/phi_c/freq_b/phi_b fields, per modality mode (see
# _update_modality_state) -- what each field actually represents changes with
# modality, so static "Carrier"/"Beat" labels were only ever accurate for
# AM-tACS/AM-TI.
#
# FM-tACS note: the plugin's own carrier/modulation wiring for freq_c/freq_b
# is swapped right now (a known bug, fix pending on the plugin side) -- the
# GUI's Beat Freq box is what actually ends up driving the FM carrier (Fc)
# once sent over the socket, and Carrier Freq drives the modulation rate
# (fm). See the swap in _on_update()/_compute_modality_waveform. Phase
# (phi_c/phi_b) is NOT swapped, only frequency -- so these labels
# intentionally pair "Modulation" with the Carrier Freq box and "Carrier"
# with the Beat Freq box, while phase keeps its normal pairing. TI's own FM
# mode has no such swap (see TI_MODE_LABELS below).
TACS_MODE_LABELS = {
    0: {"freq_c": "Carrier Freq (Hz):", "phi_c": "Carrier Phase Shift (rad):",
        "freq_b": "Frequency (Hz):", "phi_b": "Phase Shift (deg):"},
    1: {"freq_c": "Carrier Freq (Hz):", "phi_c": "Carrier Phase Shift (rad):",
        "freq_b": "Beat Freq (Hz):", "phi_b": "Beat Phase Shift (deg):"},
    # freq_c/freq_b's *labels* are swapped here (freq_c shows "Modulation
    # Freq fm", freq_b shows "Carrier Freq Fc") to match resolve_fm_terms'
    # own role swap for tACS's FM mode -- freq_b really is the carrier here,
    # freq_c really is the modulation rate. Row position is NOT swapped
    # (unlike an earlier version of this) -- freq_c's widget always stays
    # in its natural first row, freq_b's in the second, so "Carrier Freq
    # Fc" ends up displayed second for this one mode specifically.
    2: {"freq_c": "Modulation Freq fm (Hz):", "phi_c": "Carrier Phase Fc (rad):",
        "freq_b": "Carrier Freq Fc (Hz):", "phi_b": "Modulation Phase fm (deg):"},
    3: {"freq_c": "Carrier Freq (Hz):", "phi_c": "Carrier Phase Shift (rad):",
        "freq_b": "Frequency (Hz):", "phi_b": "Phase Shift (deg):"},
}
TI_MODE_LABELS = {
    0: {"freq_c": "Carrier Freq (Hz):", "phi_c": "Carrier Phase Shift (rad):",
        "freq_b": "Frequency (Hz):", "phi_b": "Phase Shift (deg):"},
    1: {"freq_c": "Carrier Freq (Hz):", "phi_c": "Carrier Phase Shift (rad):",
        "freq_b": "Beat Freq (Hz):", "phi_b": "Beat Phase Shift (deg):"},
    # freq_c/freq_b's labels ARE swapped here (unlike phi_c/phi_b just
    # below) to match resolve_fm_terms' actual role assignment for TI's FM
    # mode -- freq_b (halved) really is the carrier, freq_c really is the
    # modulation rate, so this box shows "Carrier Freq Fc" and that one
    # shows "Modulation Freq fm". phi_c/phi_b are NOT relabeled to match:
    # phi_c is always a raw-radians field and phi_b always a
    # converted-from-degrees field everywhere else in the app, so swapping
    # just their label text (without also changing which unit each field
    # expects) would make one of those labels lie about its own units --
    # see resolve_fm_terms's own comment.
    2: {"freq_c": "Modulation Freq fm (Hz):", "phi_c": "Carrier Phase (rad):",
        "freq_b": "Carrier Freq Fc (Hz):", "phi_b": "Modulation Phase (deg):"},
    3: {"freq_c": "Carrier Freq (Hz):", "phi_c": "Carrier Phase Shift (rad):",
        "freq_b": "Frequency (Hz):", "phi_b": "Phase Shift (deg):"},
}

# Initial field text / old-preset fallback values, one set per modality
# instance -- tACS keeps its long-established "70"/"0.4" starting point, the
# two TI waves start at the plugin's own Variable::Info defaults (see
# plugins/task-gen/widget.hpp), with wave 1 phase-offset by 90 degrees from
# wave 0 out of the box, matching the plugin's own default. Sum of Sines
# defaults to AM/Sine on both waves, 1022.5/977.5 Hz carriers, each
# beat-modulated at 0.4 Hz.
MODALITY_DEFAULTS = {
    "tacs": {"amp": "1.0", "freq_c": "70", "freq_b": "0.4", "phi_c": "0", "phi_b": "0",
             "mode": "0", "shape": "0", "baseline": "0.0", "fm_deviation": "5.0",
             "fan_in": "30.0", "fan_out": "30.0"},
    "ti_0": {"amp": "1.0", "freq_c": "1.0", "freq_b": "20", "phi_c": "0.0", "phi_b": "0.0",
             "mode": "0", "shape": "0", "baseline": "0.0", "fm_deviation": "5.0",
             "fan_in": "30.0", "fan_out": "30.0"},
    "ti_1": {"amp": "1.0", "freq_c": "1.0", "freq_b": "19.6", "phi_c": "0.0", "phi_b": "90.0",
             "mode": "0", "shape": "0", "baseline": "0.0", "fm_deviation": "5.0",
             "fan_in": "30.0", "fan_out": "30.0"},
    "sum_sin_0": {"amp": "1.0", "freq_c": "1022.5", "freq_b": "0.4", "phi_c": "0.0", "phi_b": "0.0",
                  "mode": "1", "shape": "0", "baseline": "0.0", "fm_deviation": "5.0",
                  "fan_in": "30.0", "fan_out": "30.0"},
    "sum_sin_1": {"amp": "1.0", "freq_c": "977.5", "freq_b": "0.4", "phi_c": "0.0", "phi_b": "0.0",
                  "mode": "1", "shape": "0", "baseline": "0.0", "fm_deviation": "5.0",
                  "fan_in": "30.0", "fan_out": "30.0"},
}


def modality_wire_keys(prefix):
    # Maps each modality's logical fields to their socket/preset JSON keys.
    # tACS keeps its pre-existing, not-fully-prefixed key names (amp_am,
    # freq_c, ... -- no "tacs_" prefix except where it always had one); each
    # TI wave's keys are "ti_<field>_0"/"ti_<field>_1"; each Sum of Sines
    # wave's keys are "<field>_sum_sin_0"/"<field>_sum_sin_1" (see
    # plugins/task-gen/widget.cpp onDataReceived).
    if prefix == "tacs":
        return {"amp": "amp_am", "freq_c": "freq_c", "freq_b": "freq_b",
                "phi_c": "phi_c", "phi_b": "phi_b", "mode": "tacs_mode",
                "shape": "tacs_shape", "baseline": "tacs_baseline",
                "fm_deviation": "tacs_fm_deviation", "fan_in": "tacs_fan_in",
                "fan_out": "tacs_fan_out"}
    if prefix in ("sum_sin_0", "sum_sin_1"):
        suffix = "_0" if prefix == "sum_sin_0" else "_1"
        return {"amp": "amp_sum_sin" + suffix, "freq_c": "freq_c_sum_sin" + suffix,
                "freq_b": "freq_b_sum_sin" + suffix, "phi_c": "phi_c_sum_sin" + suffix,
                "phi_b": "phi_b_sum_sin" + suffix, "mode": "mode_sum_sin" + suffix,
                "shape": "shape_sum_sin" + suffix, "baseline": "baseline_sum_sin" + suffix,
                "fm_deviation": "fm_deviation_sum_sin" + suffix, "fan_in": "fan_in_sum_sin" + suffix,
                "fan_out": "fan_out_sum_sin" + suffix}
    suffix = "_0" if prefix == "ti_0" else "_1"
    return {"amp": "ti_amp" + suffix, "freq_c": "ti_freq_c" + suffix,
            "freq_b": "ti_freq_b" + suffix, "phi_c": "ti_phi_c" + suffix,
            "phi_b": "ti_phi_b" + suffix, "mode": "ti_mode" + suffix,
            "shape": "ti_shape" + suffix, "baseline": "ti_baseline" + suffix,
            "fm_deviation": "ti_fm_deviation" + suffix, "fan_in": "ti_fan_in" + suffix,
            "fan_out": "ti_fan_out" + suffix}


def resolve_fm_terms(prefix, freq_c, freq_b, phi_c, phi_b):
    # Single source of truth for FM mode's carrier/modulation role
    # assignment -- both _compute_modality_waveform (preview) and
    # _on_update (outgoing socket payload) call this instead of each
    # separately re-implementing the same swap, which is what let them
    # drift out of sync with each other before.
    #
    # All five FM instances (tACS, TI's two waves, Sum of Sines' two waves)
    # need the "Carrier Freq Fc"/"Modulation Freq fm" *fields* (freq_c/
    # freq_b, by their internal identity) delivered to the opposite roles
    # their field names suggest, to match TACS_MODE_LABELS/TI_MODE_LABELS'
    # own display swap for FM mode (freq_c shows "Modulation Freq fm",
    # freq_b shows "Carrier Freq Fc" -- see those tables' own comments).
    # For TI this additionally matches hardware testing; for tACS and Sum
    # of Sines (which shares TI_MODE_LABELS for its own display) it's
    # purely so the label a user reads matches what the box actually does
    # -- without this, the box labeled "Carrier Freq Fc" would silently
    # drive the modulation rate instead.
    #
    # Returns (carrier_freq, mod_freq, carrier_phi, mod_phi_rad) -- all
    # already resolved to the units the formula needs (carrier_phi and
    # mod_phi_rad are both in radians, regardless of which raw field, rad
    # or deg, they came from).
    phi_b_rad = phi_b * np.pi / 180.0
    if prefix in ("ti_0", "ti_1"):
        # TI-only: a built-in /2 on whatever's entered into the "Modulation
        # Freq fm" box itself (same convention AM mode already uses for
        # Beat Freq), applied before the role assignment below -- so this
        # always halves that specific box's value, regardless of which role
        # it ends up playing.
        freq_b_for_formula = freq_b / 2.0
    else:
        freq_b_for_formula = freq_b
    carrier_freq, mod_freq = freq_b_for_formula, freq_c
    if prefix in ("ti_0", "ti_1"):
        # TI's phase swap can't get the same label-swap treatment as
        # frequency: phi_c is always a raw-radians field and phi_b is
        # always a converted-from-degrees field, everywhere else in the
        # app, so relabeling which one says "Carrier"/"Modulation" would
        # make one of those labels lie about its own units. The swap still
        # happens (matches _on_update's outgoing payload), just without a
        # matching label change -- see TI_MODE_LABELS.
        carrier_phi, mod_phi_rad = phi_b_rad, phi_c
    else:
        carrier_phi, mod_phi_rad = phi_c, phi_b_rad
    return carrier_freq, mod_freq, carrier_phi, mod_phi_rad


def apply_fm_wire_swap(prefix, params, keys):
    # Rewrites one modality's outgoing socket payload in place so its
    # freq_c/freq_b/phi_c/phi_b wire values match what resolve_fm_terms
    # says the preview computed -- called from _on_update only for whichever
    # wave(s) currently have Mode set to FM. mod_phi_rad is converted back
    # to a "degrees" number here since the plugin always applies its own
    # *pi/180 to whatever lands under the phi_b wire key.
    carrier_freq, mod_freq, carrier_phi, mod_phi_rad = resolve_fm_terms(
        prefix, params[keys["freq_c"]], params[keys["freq_b"]],
        params[keys["phi_c"]], params[keys["phi_b"]])
    params[keys["freq_c"]] = carrier_freq
    params[keys["freq_b"]] = mod_freq
    params[keys["phi_c"]] = carrier_phi
    params[keys["phi_b"]] = mod_phi_rad * (180.0 / np.pi)

# Matrix height scales with row count between these two bounds (in rows'
# worth of height); beyond MATRIX_MAX_VISIBLE_ROWS it stops growing and
# scrolls instead.
MATRIX_MIN_VISIBLE_ROWS = 4
MATRIX_MAX_VISIBLE_ROWS = 18

# _compute_modality_waveform's resolution budget: MODALITY_PREVIEW_OVERSAMPLE
# samples/cycle up to MODALITY_PREVIEW_POINT_CAP total points is cheap and
# looks smooth for low-frequency carriers (tACS/TI), but that flat cap
# undersamples a fast carrier over a long total duration below its own
# Nyquist rate -- e.g. Sum of Sines' ~1 kHz default carriers over an 800s
# task would land at a fraction of a sample per cycle, not just "coarse" but
# genuinely aliased into a wrong-looking curve. MODALITY_PREVIEW_MIN_SAMPLES_PER_CYCLE
# is a per-curve floor that overrides the flat cap when needed, so only the
# curves that actually require it pay the extra compute.
MODALITY_PREVIEW_OVERSAMPLE = 10
MODALITY_PREVIEW_POINT_CAP = 200_000
MODALITY_PREVIEW_MIN_SAMPLES_PER_CYCLE = 4

DEFAULT_NUM_TRIALS = 24
# Phase Shift's default sequence is the same 24-value pattern the old single
# Trial Blocks field used; every other column just repeats its single default
# across all rows (see _default_cell_text).
DEFAULT_PHASE_SHIFTS = [0, 90, 180, 90, 180, 0, 180, 90, 0, 90, 0, 180, 0, 180,
                        90, 180, 90, 0, 90, 180, 0, 180, 90, 0]


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Experiment Controller")
        # explicitly request the maximize hint: some WMs (e.g. GNOME with the
        # titlebar-buttons tweak set to minimize/close only) otherwise omit it
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint)
        self._applying_preset = False
        # one entry per modality instance ("tacs", "ti_0", "ti_1"), populated
        # by _build_modality_group; see MODALITY_DEFAULTS/modality_wire_keys
        self._modality = {}
        self.presets = self._load_presets()
        # debounce preview recompute/redraw: textChanged fires on every
        # keystroke, and recomputing+replotting on each one is what was
        # making typing lag/feel like a crash
        self._preview_debounce = QTimer(self)
        self._preview_debounce.setSingleShot(True)
        self._preview_debounce.setInterval(150)
        self._preview_debounce.timeout.connect(self._refresh_preview)
        self._build_ui()
        self._elapsed = 0.0
        self._playhead_start = None
        self._total_duration_s = None
        self._playhead_timer = QTimer(self)
        self._playhead_timer.setInterval(PLAYHEAD_INTERVAL_MS)
        self._playhead_timer.timeout.connect(self._tick_playhead)
        QTimer.singleShot(1500, self._on_startup)
        self._refresh_preview()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # a draggable splitter (rather than a fixed layout stretch ratio) so
        # the parameters/presets/connections tabs and the waveform preview
        # can be resized against each other by hand
        sections = QSplitter(Qt.Horizontal)
        sections.setChildrenCollapsible(False)
        sections.addWidget(self._build_force_group())
        sections.addWidget(self._build_preview_group())
        sections.setStretchFactor(0, 1)
        sections.setStretchFactor(1, 2)
        sections.setSizes([420, 840])
        root.addWidget(sections, 1)

        btns = QHBoxLayout()
        btns.setSpacing(10)
        #update_btn = QPushButton("Update Params")
        #update_btn.clicked.connect(self._on_update)
        unpause_btn = QPushButton("Start Experiment")
        unpause_btn.clicked.connect(self._on_unpause_task)
        pause_btn = QPushButton("End Experiment")
        pause_btn.clicked.connect(self._on_pause_task)
        show_btn = QPushButton("Show / Close Display")
        show_btn.clicked.connect(self._on_show_display)
        maximize_btn = QPushButton("Maximize / Restore")
        maximize_btn.clicked.connect(self._on_toggle_maximize)
        for b in (unpause_btn, pause_btn, show_btn, maximize_btn):
            b.setMinimumHeight(32)
            btns.addWidget(b)
        root.addLayout(btns)

    def _build_num_trials_row(self):
        # Shared by both the Task Generator matrix and the TMS matrix below
        # (see _on_num_trials_changed) -- lives at the top of the Parameters
        # tab, above the Task Generator group, since it controls both.
        row = QHBoxLayout()
        label = QLabel("Number of Trials:")
        label.setStyleSheet("font-weight: bold;")
        self.num_trials_spin = QSpinBox()
        self.num_trials_spin.setRange(1, 500)
        self.num_trials_spin.setValue(DEFAULT_NUM_TRIALS)
        row.addWidget(label)
        row.addWidget(self.num_trials_spin)
        row.addStretch(1)
        return row

    def _on_toggle_maximize(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def _build_preview_group(self):
        group = QGroupBox("Waveform Preview")
        # without an Expanding policy here, none of the root layout's top-level
        # items report as expanding, so Qt auto-caps the window's maximum size
        # to its size hint and the window becomes non-resizable/non-maximizable
        group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 16, 12, 12)
        self.preview = WaveformPreview()
        layout.addWidget(self.preview)
        return group

    def _styled_form(self, group):
        form = QFormLayout(group)
        form.setContentsMargins(12, 16, 12, 12)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return form

    def _build_force_group(self):
        main_group = QGroupBox()
        main_layout = QVBoxLayout(main_group)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(14)

        # Shared by both the Task Generator matrix below and the TMS matrix
        # further down (see _on_num_trials_changed) -- lives at the top of
        # the Parameters tab rather than inside either section, since it
        # controls both.
        main_layout.addLayout(self._build_num_trials_row())

        group = QGroupBox("Task Generator")
        form = self._styled_form(group)

        # Mode/Freq/Amplitude/DC Offset/Ramp Trigger/ISI/IF/FF/Task Length and
        # Phase Shift are all per-trial now (see plugins/task-gen/widget.hpp
        # SeqParam on the dev branch), entered as a matrix: one row per
        # trial, one column per parameter. The shared Number of Trials spin
        # box above controls the row count; each column is sent/stored as a
        # comma-joined sequence string, one entry per trial (see
        # _matrix_column_string).
        self.trial_matrix = QTableWidget()
        self.trial_matrix.setColumnCount(len(TASK_SEQ_COLUMNS))
        self.trial_matrix.setHorizontalHeaderLabels([label for _, label, _, _, _ in TASK_SEQ_COLUMNS])
        # click-drag or ctrl/shift-click to select multiple cells (even
        # across columns), then use Bulk Edit below to set them all at once
        self.trial_matrix.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.trial_matrix.setSelectionBehavior(QAbstractItemView.SelectItems)
        self._rebuild_matrix_rows(self.trial_matrix, TASK_SEQ_COLUMNS, DEFAULT_NUM_TRIALS)
        self.trial_matrix.resizeColumnsToContents()
        form.addRow(self.trial_matrix)

        bulk_row = QHBoxLayout()
        bulk_row.setSpacing(8)
        self.bulk_value_edit = QLineEdit()
        self.bulk_value_edit.setPlaceholderText("Value to apply")
        self.bulk_value_edit.setMaximumWidth(140)
        bulk_apply_btn = QPushButton("Apply to Selected Cells")
        bulk_apply_btn.setMaximumWidth(160)
        bulk_apply_btn.clicked.connect(
            lambda: self._on_bulk_apply(self.trial_matrix, TASK_SEQ_COLUMNS, self.bulk_value_edit))
        bulk_row.addWidget(QLabel("Bulk Edit:"))
        bulk_row.addWidget(self.bulk_value_edit)
        bulk_row.addWidget(bulk_apply_btn)
        bulk_row.addStretch(1)
        form.addRow(bulk_row)

        self.start_delay_edit = QLineEdit("42.0")
        self.start_delay_edit.setToolTip(
            "Seconds before the trial sequence begins (output stays at 0 "
            "until this delay elapses)."
        )
        form.addRow("Start Delay (s):", self.start_delay_edit)

        self.end_delay_edit = QLineEdit("38.0")
        self.end_delay_edit.setToolTip(
            "Seconds the output holds at 0 after the trial sequence ends."
        )
        form.addRow("End Delay (s):", self.end_delay_edit)

        # each Stimulation group is checkable: unchecking one greys out its
        # fields (Qt disables a checkable QGroupBox's children automatically)
        # and, on update, zeroes every param it owns so that stim doesn't
        # fire (see _on_update). TMS and tACS default on, TI defaults off --
        # presets restore this same default (see _apply_preset).
        # TTL/TMS trigger timing itself is per-trial now, in its own matrix
        # (separate from the Task Generator one above) -- this group's
        # checkbox is a master on/off switch on top of it, same as tACS/TI's
        # groups.
        self.group_tms = QGroupBox("Stimulation (TMS)")
        self.group_tms.setCheckable(True)
        self.group_tms.setChecked(True)
        form_tms = self._styled_form(self.group_tms)

        self.tms_matrix = QTableWidget()
        self.tms_matrix.setColumnCount(len(TMS_SEQ_COLUMNS))
        self.tms_matrix.setHorizontalHeaderLabels([label for _, label, _, _, _ in TMS_SEQ_COLUMNS])
        self.tms_matrix.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tms_matrix.setSelectionBehavior(QAbstractItemView.SelectItems)
        # only 2 columns, so stretch them to fill the full width instead of
        # shrink-wrapping to content and leaving the rest of the group blank
        self.tms_matrix.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._rebuild_matrix_rows(self.tms_matrix, TMS_SEQ_COLUMNS, DEFAULT_NUM_TRIALS)
        form_tms.addRow(self.tms_matrix)

        tms_bulk_row = QHBoxLayout()
        tms_bulk_row.setSpacing(8)
        self.tms_bulk_value_edit = QLineEdit()
        self.tms_bulk_value_edit.setPlaceholderText("Value to apply")
        self.tms_bulk_value_edit.setMaximumWidth(140)
        tms_bulk_apply_btn = QPushButton("Apply to Selected Cells")
        tms_bulk_apply_btn.setMaximumWidth(160)
        tms_bulk_apply_btn.clicked.connect(
            lambda: self._on_bulk_apply(self.tms_matrix, TMS_SEQ_COLUMNS, self.tms_bulk_value_edit))
        tms_bulk_row.addWidget(QLabel("Bulk Edit:"))
        tms_bulk_row.addWidget(self.tms_bulk_value_edit)
        tms_bulk_row.addWidget(tms_bulk_apply_btn)
        tms_bulk_row.addStretch(1)
        form_tms.addRow(tms_bulk_row)

        self.group_tacs = QGroupBox("Stimulation (tES)")
        self.group_tacs.setCheckable(True)
        self.group_tacs.setChecked(True)
        form0 = self._styled_form(self.group_tacs)
        self._build_modality_group(form0, "tacs", TACS_MODE_OPTIONS, TACS_MODE_LABELS, self.group_tacs)

        # TI's two outputs are each fully independently configurable now
        # (own Mode/Shape/Amplitude/Carrier & Beat Freq+Phase/Baseline/FM
        # Deviation/Fan In+Out -- see GeneratorTI::set_output in
        # plugins/task-gen/gen_ti.cpp, now an identical state machine to
        # tACS's), so this group just stacks two sub-groups rather than
        # being a single form.
        self.group_ti = QGroupBox("Stimulation (TIS)")
        self.group_ti.setCheckable(True)
        self.group_ti.setChecked(False)
        ti_layout = QVBoxLayout(self.group_ti)
        ti_layout.setContentsMargins(12, 16, 12, 12)
        ti_layout.setSpacing(14)

        ti0_box = QGroupBox("TI Output 1")
        ti0_form = self._styled_form(ti0_box)
        self._build_modality_group(ti0_form, "ti_0", TI_MODE_OPTIONS, TI_MODE_LABELS, self.group_ti)
        ti_layout.addWidget(ti0_box)

        ti1_box = QGroupBox("TI Output 2")
        ti1_form = self._styled_form(ti1_box)
        self._build_modality_group(ti1_form, "ti_1", TI_MODE_OPTIONS, TI_MODE_LABELS, self.group_ti)
        ti_layout.addWidget(ti1_box)

        # Sum of Sines: two fully independent tACS-style generators, each
        # configured the same way as tACS/TI (own Mode/Shape/Amplitude/
        # Carrier & Beat Freq+Phase/Baseline/FM Deviation/Fan In+Out), summed
        # together into one dedicated output channel (see sumSinWave0/
        # sumSinWave1 in plugins/task-gen/widget.cpp/hpp) -- unlike TI's two
        # outputs, which stay physically separate, this sum is the actual
        # real output.
        self.group_sum_sin = QGroupBox("Stimulation (Sum of Sines)")
        self.group_sum_sin.setCheckable(True)
        self.group_sum_sin.setChecked(False)
        sum_sin_layout = QVBoxLayout(self.group_sum_sin)
        sum_sin_layout.setContentsMargins(12, 16, 12, 12)
        sum_sin_layout.setSpacing(14)

        sum_sin0_box = QGroupBox("Sum of Sines Output 1")
        sum_sin0_form = self._styled_form(sum_sin0_box)
        self._build_modality_group(sum_sin0_form, "sum_sin_0", SUM_SIN_MODE_OPTIONS, TI_MODE_LABELS, self.group_sum_sin)
        sum_sin_layout.addWidget(sum_sin0_box)

        sum_sin1_box = QGroupBox("Sum of Sines Output 2")
        sum_sin1_form = self._styled_form(sum_sin1_box)
        self._build_modality_group(sum_sin1_form, "sum_sin_1", SUM_SIN_MODE_OPTIONS, TI_MODE_LABELS, self.group_sum_sin)
        sum_sin_layout.addWidget(sum_sin1_box)

        # feeds back off eeg-processor's live band power / baseline mean+std
        # (see plugins/task-gen/widget.cpp bpModulationAP): the baseline is
        # itself computed over eeg-processor's Calibration Window, which is
        # derived from Start Delay + ISI Length above, not user-set here
        self.group_bp_am = QGroupBox("EEG Modulation (Band Power AM)")
        self.group_bp_am.setCheckable(True)
        self.group_bp_am.setChecked(False)
        form_bp_am = self._styled_form(self.group_bp_am)

        self.bp_am_gain_func_combo = QComboBox()
        self.bp_am_gain_func_combo.addItem("Linear", 0)
        self.bp_am_gain_func_combo.addItem("Sigmoid", 1)
        self.bp_am_k_edit = QLineEdit("1.0")
        self.bp_am_k_edit.setToolTip(
            "Steepness/gain factor for the band-power-to-stimulation-amplitude "
            "mapping function; negative for inverse amplitude modulation."
        )
        self.bp_am_min_edit = QLineEdit("0.0")
        self.bp_am_min_edit.setToolTip(
            "Minimum stimulation amplitude output by the band-power-driven "
            "gain function."
        )
        self.bp_am_max_edit = QLineEdit("1.0")
        self.bp_am_max_edit.setToolTip(
            "Maximum stimulation amplitude output by the band-power-driven "
            "gain function."
        )
        self.bp_am_mid_edit = QLineEdit("0.0")
        self.bp_am_mid_edit.setToolTip(
            "Band power value (z-scored against the calibration baseline) at "
            "the midpoint of the Sigmoid gain function."
        )

        form_bp_am.addRow("Gain Function:", self.bp_am_gain_func_combo)
        form_bp_am.addRow("K Value:", self.bp_am_k_edit)
        form_bp_am.addRow("Min Stim Amplitude:", self.bp_am_min_edit)
        form_bp_am.addRow("Max Stim Amplitude:", self.bp_am_max_edit)
        form_bp_am.addRow("Band Power Midpoint:", self.bp_am_mid_edit)

        group1 = QGroupBox("Force Sensor")
        form1 = self._styled_form(group1)

        self.mult_edit   = QLineEdit("0.1")
        self.foffset_edit = QLineEdit("0.07")

        form1.addRow("Multiplier:", self.mult_edit)
        form1.addRow("Offset (V):", self.foffset_edit)

        group2 = QGroupBox("Visualizer")
        form2 = self._styled_form(group2)

        self.mf1_edit   = QLineEdit("100.0")
        self.mf2_edit   = QLineEdit("39.0")
        self.mf3_edit   = QLineEdit("38.0")
        self.alpha_edit = QLineEdit("5.0")
        self.dist_edit  = QLineEdit("1.0")

        form2.addRow("Max Force 1:", self.mf1_edit)
        form2.addRow("Max Force 2:", self.mf2_edit)
        form2.addRow("Max Force 3:", self.mf3_edit)
        form2.addRow("Alpha:",       self.alpha_edit)
        form2.addRow("Dist:",        self.dist_edit)

        # USE_TACS/USE_TIS/USE_TMS and their carrier frequencies are NOT set
        # here -- they're derived straight from the Stimulation (tACS/TI/TMS)
        # groups above (see _on_update), so this group only covers the
        # eeg-processor parameters with no equivalent field anywhere else.
        group3 = QGroupBox("EEG Processor")
        form3 = self._styled_form(group3)

        self.notch_q_edit = QLineEdit("35.0")
        self.notch_q_edit.setToolTip("Q-factor for the tACS/tIS notch filters.")
        self.tms_blanking_edit = QLineEdit("5.0")
        self.tms_blanking_edit.setToolTip(
            "Time in milliseconds to blank the signal after a TMS pulse."
        )
        self.bp_low_edit = QLineEdit("8.0")
        self.bp_low_edit.setToolTip("Low cutoff frequency (Hz) for the bandpass filter.")
        self.bp_high_edit = QLineEdit("12.0")
        self.bp_high_edit.setToolTip("High cutoff frequency (Hz) for the bandpass filter.")
        self.sample_rate_edit = QLineEdit("10000.0")
        self.sample_rate_edit.setToolTip(
            "Rate execute() runs at (1 / RTXI real-time period), not the "
            "source device's own ADC rate."
        )
        self.window_seconds_edit = QLineEdit("1.0")
        self.window_seconds_edit.setToolTip("Size of the analysis window (seconds) used for band power/iAPF/phase.")

        form3.addRow("Notch Q-factor:", self.notch_q_edit)
        form3.addRow("TMS Blanking Time (ms):", self.tms_blanking_edit)
        form3.addRow("Bandpass Low Cutoff (Hz):", self.bp_low_edit)
        form3.addRow("Bandpass High Cutoff (Hz):", self.bp_high_edit)
        form3.addRow("Sample Rate (Hz):", self.sample_rate_edit)
        form3.addRow("Window Size (s):", self.window_seconds_edit)

        self.eeg_stream_edit = QLineEdit("actiCHamp 5001 12120127")
        self.eeg_stream_edit.setToolTip(
            "LSL stream name to resolve and connect to. Left blank to use "
            "whatever LSL stream is available."
        )

        main_layout.addWidget(group)
        main_layout.addWidget(self.group_tms)
        main_layout.addWidget(self.group_tacs)
        main_layout.addWidget(self.group_ti)
        main_layout.addWidget(self.group_sum_sin)
        main_layout.addWidget(self.group_bp_am)
        main_layout.addWidget(group1)
        main_layout.addWidget(group2)
        main_layout.addWidget(group3)
        main_layout.addStretch(1)

        # tACS/TI's own fields (Amplitude, Carrier/Beat Freq+Phase, Baseline,
        # FM Deviation, Fan In/Out, Mode, Shape) are wired up inside
        # _build_modality_group already.
        for edit in (self.mf1_edit, self.mf2_edit, self.mf3_edit,
                     self.start_delay_edit, self.end_delay_edit):
            edit.textChanged.connect(self._schedule_refresh)
        self.trial_matrix.cellChanged.connect(self._schedule_refresh)
        self.trial_matrix.cellChanged.connect(self._on_preset_param_edited)
        self.tms_matrix.cellChanged.connect(self._schedule_refresh)
        self.tms_matrix.cellChanged.connect(self._on_preset_param_edited)
        self.num_trials_spin.valueChanged.connect(self._on_num_trials_changed)

        # each Stimulation group's checkbox both hides/shows its preview
        # panel (immediately, not debounced -- a discrete on/off flip) and
        # deselects the active preset on a manual toggle, same as
        # hand-editing a preset-controlled field below
        for group in (self.group_tms, self.group_tacs, self.group_ti, self.group_sum_sin):
            group.toggled.connect(self._refresh_preview)
            group.toggled.connect(self._on_preset_param_edited)
        # Band Power AM has no waveform preview (it's driven by live EEG
        # feedback, not something previewable offline), so only wire preset
        # deselection, not _refresh_preview
        self.group_bp_am.toggled.connect(self._on_preset_param_edited)

        # while Band Power AM is enabled, the tACS/TI Amplitude fields no
        # longer set the live output directly -- bpModulationAP() in
        # plugins/task-gen/widget.cpp uses them only as the Linear gain
        # function's baseline (and ignores them entirely in Sigmoid mode),
        # continuously overriding the actual output amplitude from band
        # power -- so grey them out rather than leave them editable and
        # misleading. Also re-evaluated on the TI/tES groups' own toggle
        # (not just BP AM's), since a checkable QGroupBox re-enables its
        # children automatically when checked -- without this, turning TI
        # back on while BP AM is still on would incorrectly re-enable TI
        # Amplitude too. tES/TI use _update_modality_state instead of the
        # plain amplitude-only update, since the same re-enable-on-check
        # problem applies to Carrier/Beat Freq/Phase and Baseline/FM
        # Deviation too -- which of those are even relevant depends on the
        # selected Mode, not just whether the group is checked.
        self.group_bp_am.toggled.connect(self._update_amp_gating)
        self.group_tacs.toggled.connect(self._on_group_tacs_toggled)
        self.group_ti.toggled.connect(self._on_group_ti_toggled)
        # Sum of Sines isn't touched by Band Power AM at all (bpModulationAP
        # in plugins/task-gen/widget.cpp only overrides tACS/TI amplitude),
        # so its own group toggle is wired separately, without group_bp_am.
        self.group_sum_sin.toggled.connect(self._on_group_sum_sin_toggled)
        self._update_modality_state("tacs")
        self._update_modality_state("ti_0")
        self._update_modality_state("ti_1")
        self._update_modality_state("sum_sin_0")
        self._update_modality_state("sum_sin_1")

        # the stacked parameter groups need ~1177px to lay out without
        # clipping; scroll instead of forcing the window itself to be that
        # tall, which was preventing it from fitting/maximizing on smaller
        # screens
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(main_group)

        tabs = QTabWidget()
        tabs.setTabPosition(QTabWidget.West)
        tabs.addTab(scroll, "Parameters")
        tabs.addTab(self._build_presets_tab(), "Presets")
        tabs.addTab(self._build_probing_tab(), "Connections")
        return tabs

    # presets live as JSON files under PRESETS_DIR, one file per preset,
    # each specifying every parameter value (see _load_presets/_apply_preset)
    PRESETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")

    def _load_presets(self):
        presets = []
        for path in sorted(glob.glob(os.path.join(self.PRESETS_DIR, "*.json"))):
            name = os.path.splitext(os.path.basename(path))[0]
            try:
                with open(path) as f:
                    params = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                print(f"[gui] failed to load preset {path}: {e}")
                continue
            presets.append((name, params))
        return presets

    def _build_presets_tab(self):
        group = QGroupBox()
        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(10)
        # use an explicit QButtonGroup (rather than relying on QRadioButton's
        # implicit same-parent exclusivity) so the selection can be cleared
        # programmatically when a preset's params are hand-edited
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)
        # its own layout (rather than adding radios straight to `layout`) so
        # the list can be cleared and rebuilt in place when a preset is
        # added, without disturbing the stretch/new-preset row below it
        self._presets_list_layout = QVBoxLayout()
        self._presets_list_layout.setSpacing(10)
        layout.addLayout(self._presets_list_layout)
        for name, params in self.presets:
            self._add_preset_radio(name, params)
        layout.addStretch(1)

        new_preset_row = QHBoxLayout()
        self.new_preset_name_edit = QLineEdit()
        self.new_preset_name_edit.setPlaceholderText("New preset name")
        new_preset_btn = QPushButton("New Preset")
        new_preset_btn.clicked.connect(self._on_new_preset)
        new_preset_row.addWidget(self.new_preset_name_edit, 1)
        new_preset_row.addWidget(new_preset_btn)
        layout.addLayout(new_preset_row)

        overwrite_row = QHBoxLayout()
        self.overwrite_preset_combo = QComboBox()
        overwrite_btn = QPushButton("Overwrite Preset")
        overwrite_btn.clicked.connect(self._on_overwrite_preset)
        overwrite_row.addWidget(self.overwrite_preset_combo, 1)
        overwrite_row.addWidget(overwrite_btn)
        layout.addLayout(overwrite_row)
        self._refresh_overwrite_combo()

        # wrapped in a scroll area, same as the Parameters tab: as more
        # presets are added the list just grows and scrolls instead of
        # clipping. The addStretch(1) above still pushes New Preset/
        # Overwrite Preset to the bottom of the visible area while there's
        # room, shrinking to fill that gap as the list grows.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(group)
        return scroll

    def _add_preset_radio(self, name, params):
        radio = QRadioButton(name)
        radio.setMinimumHeight(36)
        # fills the tab's full width instead of shrink-wrapping to its own
        # text and sitting in the top-left corner
        radio.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        radio.toggled.connect(
            lambda checked, p=params: self._apply_preset(p) if checked else None
        )
        self.preset_group.addButton(radio)
        self._presets_list_layout.addWidget(radio)

    def _rebuild_presets_list(self):
        for button in self.preset_group.buttons():
            self.preset_group.removeButton(button)
        while self._presets_list_layout.count():
            item = self._presets_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for name, params in self.presets:
            self._add_preset_radio(name, params)
        self._refresh_overwrite_combo()

    def _refresh_overwrite_combo(self):
        self.overwrite_preset_combo.clear()
        for name, _ in self.presets:
            self.overwrite_preset_combo.addItem(name)

    def _default_cell_text(self, columns, col, row):
        key = columns[col][0]
        if key == "phase_shifts":
            return str(DEFAULT_PHASE_SHIFTS[row % len(DEFAULT_PHASE_SHIFTS)])
        return columns[col][2]

    def _make_mode_combo(self):
        combo = QComboBox()
        for label, value in MODE_OPTIONS:
            combo.addItem(label, value)
        combo.currentIndexChanged.connect(self._schedule_refresh)
        combo.currentIndexChanged.connect(self._on_preset_param_edited)
        return combo

    def _make_bool_checkbox(self):
        # wrapped in a container so the checkbox centers in the cell rather
        # than sitting flush against its left edge. Shared by any 0/1 column
        # (Ramp Trigger, TTL Enabled).
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignCenter)
        checkbox = QCheckBox()
        checkbox.toggled.connect(self._schedule_refresh)
        checkbox.toggled.connect(self._on_preset_param_edited)
        layout.addWidget(checkbox)
        container.checkbox = checkbox
        return container

    def _set_cell_text(self, table, columns, row, col, text):
        # Dispatches by column kind: Mode is a dropdown, checkbox columns
        # (Ramp Trigger, TTL Enabled) are a checkbox (setCellWidget),
        # everything else is a plain editable item.
        kind = columns[col][4]
        text = str(text).strip()
        if kind == "mode":
            widget = table.cellWidget(row, col)
            if widget is None:
                widget = self._make_mode_combo()
                table.setCellWidget(row, col, widget)
            try:
                mode_val = int(float(text)) if text else 0
            except ValueError:
                mode_val = 0
            idx = widget.findData(mode_val)
            widget.setCurrentIndex(idx if idx >= 0 else 0)
        elif kind == "checkbox":
            widget = table.cellWidget(row, col)
            if widget is None:
                widget = self._make_bool_checkbox()
                table.setCellWidget(row, col, widget)
            try:
                checked = bool(int(float(text))) if text else False
            except ValueError:
                checked = text.lower() in ("true", "on", "yes")
            widget.checkbox.setChecked(checked)
        else:
            item = table.item(row, col)
            if item is None:
                item = QTableWidgetItem()
                table.setItem(row, col, item)
            item.setText(text)

    def _get_cell_text(self, table, columns, row, col):
        kind = columns[col][4]
        if kind == "mode":
            widget = table.cellWidget(row, col)
            return str(widget.currentData()) if widget is not None else columns[col][2]
        if kind == "checkbox":
            widget = table.cellWidget(row, col)
            return "1" if (widget is not None and widget.checkbox.isChecked()) else "0"
        item = table.item(row, col)
        return item.text().strip() if item is not None else ""

    def _update_matrix_size(self, table):
        # Grows/shrinks the matrix's height with its row count, between a
        # floor (never so short it's awkward to use with few trials) and a
        # ceiling (stops growing and scrolls instead once it has plenty of
        # rows visible already).
        row_h = table.verticalHeader().defaultSectionSize()
        header_h = table.horizontalHeader().height()
        frame = 2 * table.frameWidth()
        visible_rows = max(MATRIX_MIN_VISIBLE_ROWS, min(table.rowCount(), MATRIX_MAX_VISIBLE_ROWS))
        table.setFixedHeight(header_h + visible_rows * row_h + frame)

    def _rebuild_matrix_rows(self, table, columns, n):
        # Resizes a trial matrix to n rows. New rows copy the last existing
        # row's values (so extending a pattern is a single spin-box bump);
        # the very first population (old_rows == 0) seeds every column's
        # per-row default instead.
        old_rows = table.rowCount()
        table.setRowCount(n)
        table.setVerticalHeaderLabels([str(r + 1) for r in range(n)])
        for r in range(old_rows, n):
            for c in range(len(columns)):
                text = (self._get_cell_text(table, columns, old_rows - 1, c) if old_rows > 0
                       else self._default_cell_text(columns, c, r))
                self._set_cell_text(table, columns, r, c, text)
        self._update_matrix_size(table)

    def _on_num_trials_changed(self):
        n = self.num_trials_spin.value()
        self._rebuild_matrix_rows(self.trial_matrix, TASK_SEQ_COLUMNS, n)
        self._rebuild_matrix_rows(self.tms_matrix, TMS_SEQ_COLUMNS, n)
        self._on_preset_param_edited()
        self._schedule_refresh()

    def _on_bulk_apply(self, table, columns, value_edit):
        # Applies one value to every selected cell in the given matrix,
        # regardless of column kind (numeric text, Mode's dropdown, or a
        # checkbox column).
        value = value_edit.text().strip()
        if not value:
            return
        selected = table.selectedIndexes()
        if not selected:
            QMessageBox.information(
                self, "No cells selected",
                "Click and drag (or ctrl/shift-click) to select one or more "
                "matrix cells first."
            )
            return
        for index in selected:
            self._set_cell_text(table, columns, index.row(), index.column(), value)
        self._on_preset_param_edited()
        self._schedule_refresh()

    def _matrix_column_values(self, table, columns, col, cast):
        values = []
        for r in range(table.rowCount()):
            text = self._get_cell_text(table, columns, r, col)
            values.append(cast(text) if text else cast(0))
        return values

    def _matrix_column_string(self, table, columns, col):
        return ",".join(self._get_cell_text(table, columns, r, col) for r in range(table.rowCount()))

    def _set_matrix_from_strings(self, table, columns, values, n):
        # values: {seq key: comma-joined string}, cycled out to exactly n
        # rows (short columns cycle, mirroring buildUintSequence/
        # buildDoubleSequence in plugins/task-gen/widget.cpp). n is passed
        # in (rather than inferred per matrix) so the Task Generator and TMS
        # matrices -- driven by the same Number of Trials spin box -- always
        # end up with exactly the same row count.
        parsed = {key: [tok.strip() for tok in value.split(",") if tok.strip() != ""]
                  for key, value in values.items()}
        table.setRowCount(n)
        table.setVerticalHeaderLabels([str(r + 1) for r in range(n)])
        for c, (key, _label, _default, _typ, _kind) in enumerate(columns):
            vals = parsed.get(key, [])
            for r in range(n):
                text = vals[r % len(vals)] if vals else self._default_cell_text(columns, c, r)
                self._set_cell_text(table, columns, r, c, text)
        self._update_matrix_size(table)

    def _trial_params(self):
        # One dict per trial, merging both matrices' columns together --
        # mirrors Component::buildTrialParams in plugins/task-gen/widget.cpp.
        # Both matrices are always kept at the same row count (see
        # _on_num_trials_changed/_set_matrix_from_strings), so they line up
        # trial-for-trial by index.
        task_columns = {key: self._matrix_column_values(self.trial_matrix, TASK_SEQ_COLUMNS, i, typ)
                        for i, (key, _label, _default, typ, _kind) in enumerate(TASK_SEQ_COLUMNS)}
        tms_columns = {key: self._matrix_column_values(self.tms_matrix, TMS_SEQ_COLUMNS, i, typ)
                      for i, (key, _label, _default, typ, _kind) in enumerate(TMS_SEQ_COLUMNS)}
        n = self.trial_matrix.rowCount()
        return [
            {
                "mode": task_columns["mode"][i],
                "freq": task_columns["freq"][i],
                "amplitude": task_columns["amplitude"][i],
                "dc_offset": task_columns["dc_offset"][i],
                "ramp_trigger": task_columns["ramp_trigger"][i],
                "isi_len": task_columns["isi_len"][i],
                "if_len": task_columns["if_len"][i],
                "ff_len": task_columns["ff_len"][i],
                "task_len": task_columns["task_len"][i],
                "phase_shift": task_columns["phase_shifts"][i],
                "ttl_trigger_offset": tms_columns["ttl_trigger_offset"][i],
                "ttl_enabled": tms_columns["ttl_enabled"][i],
            }
            for i in range(n)
        ]

    def _collect_modality_params(self, prefix):
        # {wire key: value} for one modality instance's fields -- inverse of
        # _apply_modality_params, keyed via modality_wire_keys so tACS/TI's
        # differing key-naming conventions live in exactly one place.
        m = self._modality[prefix]
        keys = modality_wire_keys(prefix)
        return {
            keys["amp"]: float(m["amp"].text()),
            keys["freq_c"]: float(m["freq_c"].text()),
            keys["freq_b"]: float(m["freq_b"].text()),
            keys["phi_c"]: float(m["phi_c"].text()),
            keys["phi_b"]: float(m["phi_b"].text()),
            keys["mode"]: self._modality_mode_value(prefix),
            keys["shape"]: self._modality_shape_value(prefix),
            keys["baseline"]: float(m["baseline"].text()),
            keys["fm_deviation"]: float(m["fm_deviation"].text()),
            keys["fan_in"]: float(m["fan_in"].text()),
            keys["fan_out"]: float(m["fan_out"].text()),
        }

    def _collect_current_params(self):
        # inverse of _apply_preset: reads every field a preset covers
        # straight from the current UI state. mode/freq/amplitude/dc_offset/
        # ramp_trigger/isi_len/if_len/ff_len/task_len/phase_shifts are each
        # stored as one comma-joined string, one entry per trial -- same
        # format sent over the socket (see _on_update).
        params = {
            "num_trials": self.trial_matrix.rowCount(),
            "mode": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, MODE_COL),
            "freq": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, FREQ_COL),
            "isi_len": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, ISI_COL),
            "if_len": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, IF_COL),
            "task_len": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, TASK_COL),
            "ff_len": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, FF_COL),
            "dc_offset": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, DC_COL),
            "amplitude": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, AMP_COL),
            "ramp_trigger": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, RAMP_COL),
            "phase_shifts": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, PHASE_COL),
            "ttl_trigger_offset": self._matrix_column_string(self.tms_matrix, TMS_SEQ_COLUMNS, TTL_OFFSET_COL),
            "ttl_enabled": self._matrix_column_string(self.tms_matrix, TMS_SEQ_COLUMNS, TTL_ENABLED_COL),
            "start_delay": float(self.start_delay_edit.text()),
            "end_delay": float(self.end_delay_edit.text()),
            "tms_enabled": self.group_tms.isChecked(),
            "tacs_enabled": self.group_tacs.isChecked(),
            "ti_enabled": self.group_ti.isChecked(),
            "sum_sin_enabled": self.group_sum_sin.isChecked(),
            "bp_am_enabled": self.group_bp_am.isChecked(),
            "gain_func": self.bp_am_gain_func_combo.currentData(),
            "k_value": float(self.bp_am_k_edit.text()),
            "min_stim_amp": float(self.bp_am_min_edit.text()),
            "max_stim_amp": float(self.bp_am_max_edit.text()),
            "mid_point": float(self.bp_am_mid_edit.text()),
            "multiplier": float(self.mult_edit.text()),
            "offset": float(self.foffset_edit.text()),
            "max_force_1": float(self.mf1_edit.text()),
            "max_force_2": float(self.mf2_edit.text()),
            "max_force_3": float(self.mf3_edit.text()),
            "alpha": float(self.alpha_edit.text()),
            "dist": float(self.dist_edit.text()),
            "notch_q": float(self.notch_q_edit.text()),
            "tms_blanking_time": float(self.tms_blanking_edit.text()),
            "bp_low": float(self.bp_low_edit.text()),
            "bp_high": float(self.bp_high_edit.text()),
            "sample_rate": float(self.sample_rate_edit.text()),
            "window_seconds": float(self.window_seconds_edit.text()),
        }
        params.update(self._collect_modality_params("tacs"))
        params.update(self._collect_modality_params("ti_0"))
        params.update(self._collect_modality_params("ti_1"))
        params.update(self._collect_modality_params("sum_sin_0"))
        params.update(self._collect_modality_params("sum_sin_1"))
        return params

    def _write_preset(self, name, params):
        path = os.path.join(self.PRESETS_DIR, f"{name}.json")
        os.makedirs(self.PRESETS_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(params, f, indent=2)
            f.write("\n")
        self.presets = self._load_presets()
        self._rebuild_presets_list()

    def _on_new_preset(self):
        name = self.new_preset_name_edit.text().strip()
        if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            QMessageBox.warning(
                self, "Invalid preset name",
                "Preset name must be non-empty and contain only letters, "
                "numbers, underscores, and hyphens."
            )
            return

        path = os.path.join(self.PRESETS_DIR, f"{name}.json")
        if os.path.exists(path):
            QMessageBox.warning(
                self, "Preset already exists",
                f'A preset named "{name}" already exists. Use "Overwrite '
                'Preset" below to replace it instead.'
            )
            return

        try:
            params = self._collect_current_params()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid parameters",
                                f"Can't save preset: {e}")
            return

        self._write_preset(name, params)
        self.new_preset_name_edit.clear()

    def _on_overwrite_preset(self):
        name = self.overwrite_preset_combo.currentText()
        if not name:
            QMessageBox.warning(self, "No preset selected",
                                "There are no existing presets to overwrite.")
            return

        reply = QMessageBox.question(
            self, "Overwrite preset?",
            f'Overwrite the existing preset "{name}" with the current parameters?',
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        try:
            params = self._collect_current_params()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid parameters",
                                f"Can't save preset: {e}")
            return

        self._write_preset(name, params)

    def _apply_modality_params(self, prefix, params):
        # writes one modality instance's fields from a {wire key: value}
        # dict -- inverse of _collect_modality_params. .get() with
        # MODALITY_DEFAULTS fallbacks: presets saved before tES
        # modalities/TI's per-wave refactor existed won't have these keys.
        m = self._modality[prefix]
        keys = modality_wire_keys(prefix)
        defaults = MODALITY_DEFAULTS[prefix]
        m["amp"].setText(str(params.get(keys["amp"], defaults["amp"])))
        m["freq_c"].setText(str(params.get(keys["freq_c"], defaults["freq_c"])))
        m["freq_b"].setText(str(params.get(keys["freq_b"], defaults["freq_b"])))
        m["phi_c"].setText(str(params.get(keys["phi_c"], defaults["phi_c"])))
        m["phi_b"].setText(str(params.get(keys["phi_b"], defaults["phi_b"])))
        m["baseline"].setText(str(params.get(keys["baseline"], defaults["baseline"])))
        m["fm_deviation"].setText(str(params.get(keys["fm_deviation"], defaults["fm_deviation"])))
        m["fan_in"].setText(str(params.get(keys["fan_in"], defaults["fan_in"])))
        m["fan_out"].setText(str(params.get(keys["fan_out"], defaults["fan_out"])))
        mode_btn = m["mode_group"].button(int(params.get(keys["mode"], defaults["mode"])))
        if mode_btn is not None:
            mode_btn.setChecked(True)
        shape_idx = m["shape_combo"].findData(int(params.get(keys["shape"], defaults["shape"])))
        m["shape_combo"].setCurrentIndex(shape_idx if shape_idx >= 0 else 0)

    def _apply_preset(self, params):
        # each preset JSON specifies every parameter, so this just writes
        # every field straight from it -- no separate default state needed
        self._applying_preset = True

        if "phase_shifts" in params:
            # current format: every Task Generator field is already a
            # comma-joined per-trial sequence string
            isi_values = [t.strip() for t in str(params["isi_len"]).split(",") if t.strip()]
            if_values = [t.strip() for t in str(params["if_len"]).split(",") if t.strip()]
            n = len(isi_values) or DEFAULT_NUM_TRIALS
            task_columns = {
                "mode": str(params["mode"]),
                "freq": str(params["freq"]),
                "amplitude": str(params["amplitude"]),
                "dc_offset": str(params["dc_offset"]),
                "ramp_trigger": str(params["ramp_trigger"]),
                "isi_len": str(params["isi_len"]),
                "if_len": str(params["if_len"]),
                "ff_len": str(params["ff_len"]),
                "task_len": str(params["task_len"]),
                "phase_shifts": str(params["phase_shifts"]),
            }
        else:
            # oldest-format preset (saved before per-trial sequences
            # existed): one scalar value applies to every trial, and only
            # "trial_blocks" (now "phase_shifts") was ever per-trial --
            # repeat each scalar across that many trials so the matrix
            # reproduces the same waveform the old single-value fields used
            # to send.
            phase_shifts = str(params["trial_blocks"])
            n = len([t for t in phase_shifts.split(",") if t.strip()]) or DEFAULT_NUM_TRIALS
            isi_values = [str(params["isi_len"])] * n
            if_values = [str(params["if_len"])] * n
            task_columns = {
                "mode": ",".join([str(params["mode"])] * n),
                "freq": ",".join([str(params["freq"])] * n),
                "amplitude": ",".join([str(params["amplitude"])] * n),
                "dc_offset": ",".join([str(params["dc_offset"])] * n),
                "ramp_trigger": ",".join([str(int(params["ramp_trigger"]))] * n),
                "isi_len": ",".join(isi_values),
                "if_len": ",".join(if_values),
                "ff_len": ",".join([str(params["ff_len"])] * n),
                "task_len": ",".join([str(params["task_len"])] * n),
                "phase_shifts": phase_shifts,
            }

        if "ttl_trigger_offset" in params:
            # current format: TTL trigger timing is already per-trial
            tms_columns = {
                "ttl_trigger_offset": str(params["ttl_trigger_offset"]),
                "ttl_enabled": str(params["ttl_enabled"]),
            }
        else:
            # preset saved before the TTL sync fix: ttl_trigger_time was a
            # single global value measured from the START OF THE TRIAL (ISI
            # start), defaulting to isi_len+if_len, whereas the new
            # ttl_trigger_offset is measured from the ISI+IF boundary (task
            # onset) -- subtract each trial's own isi_len+if_len so the
            # migrated offset lands on the exact same absolute trigger
            # sample the old global value used to produce.
            ttl_trigger_time = float(params["ttl_trigger_time"])
            ttl_offsets = [str(ttl_trigger_time - float(isi) - float(iflen))
                          for isi, iflen in zip(isi_values, if_values)]
            ttl_enabled_value = "1" if params["tms_enabled"] else "0"
            tms_columns = {
                "ttl_trigger_offset": ",".join(ttl_offsets),
                "ttl_enabled": ",".join([ttl_enabled_value] * len(isi_values)),
            }

        # both matrices are always resized to the exact same n, driven by
        # the one shared Number of Trials spin box
        self.num_trials_spin.setValue(n)
        self._set_matrix_from_strings(self.trial_matrix, TASK_SEQ_COLUMNS, task_columns, n)
        self._set_matrix_from_strings(self.tms_matrix, TMS_SEQ_COLUMNS, tms_columns, n)

        self.start_delay_edit.setText(str(params["start_delay"]))
        self.end_delay_edit.setText(str(params["end_delay"]))

        self.group_tms.setChecked(bool(params["tms_enabled"]))

        self.group_tacs.setChecked(bool(params["tacs_enabled"]))
        # tACS's wire keys never changed (amp_am/freq_c/freq_b/phi_c/phi_b),
        # only gained new ones (tacs_mode/tacs_shape/tacs_baseline/
        # tacs_fm_deviation), which _apply_modality_params already falls
        # back to defaults for -- no separate migration needed.
        self._apply_modality_params("tacs", params)

        self.group_ti.setChecked(bool(params["ti_enabled"]))
        if "ti_amp_0" in params:
            # current format: each TI wave's fields are already present
            ti0_params, ti1_params = params, params
        else:
            # pre-refactor TI preset: one shared amplitude/fan in/out for
            # both waves, wave 0 was a plain oscillator with no phase
            # (ti_freq_0), wave 1 added a phase offset (ti_freq_1/ti_phi) --
            # migrate each into the new Mode 0 (TI)/Shape 0 (Sine)
            # equivalent, which reproduces the exact same plain-oscillator
            # waveform each used to send.
            shared_amp = params.get("ti_amp", 5.0)
            shared_fan_in = params.get("ti_fan_in", 30.0)
            shared_fan_out = params.get("ti_fan_out", 30.0)
            ti0_params = {
                "ti_amp_0": shared_amp, "ti_freq_c_0": 1.0, "ti_freq_b_0": params.get("ti_freq_0", 1.0),
                "ti_phi_c_0": 0.0, "ti_phi_b_0": 0.0, "ti_mode_0": 0, "ti_shape_0": 0,
                "ti_baseline_0": 0.0, "ti_fm_deviation_0": 5.0,
                "ti_fan_in_0": shared_fan_in, "ti_fan_out_0": shared_fan_out,
            }
            ti1_params = {
                "ti_amp_1": shared_amp, "ti_freq_c_1": 1.0, "ti_freq_b_1": params.get("ti_freq_1", 2.0),
                "ti_phi_c_1": 0.0, "ti_phi_b_1": params.get("ti_phi", 90.0), "ti_mode_1": 0, "ti_shape_1": 0,
                "ti_baseline_1": 0.0, "ti_fm_deviation_1": 5.0,
                "ti_fan_in_1": shared_fan_in, "ti_fan_out_1": shared_fan_out,
            }
        self._apply_modality_params("ti_0", ti0_params)
        self._apply_modality_params("ti_1", ti1_params)

        # .get() with defaults: presets saved before Sum of Sines existed
        # won't have these keys, and _apply_modality_params already falls
        # back to MODALITY_DEFAULTS["sum_sin_0"/"sum_sin_1"] for the rest
        self.group_sum_sin.setChecked(bool(params.get("sum_sin_enabled", False)))
        self._apply_modality_params("sum_sin_0", params)
        self._apply_modality_params("sum_sin_1", params)

        # .get() with defaults: presets saved before Band Power AM existed
        # won't have these keys
        self.group_bp_am.setChecked(bool(params.get("bp_am_enabled", False)))
        self.bp_am_gain_func_combo.setCurrentIndex(
            self.bp_am_gain_func_combo.findData(params.get("gain_func", 0)))
        self.bp_am_k_edit.setText(str(params.get("k_value", 1.0)))
        self.bp_am_min_edit.setText(str(params.get("min_stim_amp", 0.0)))
        self.bp_am_max_edit.setText(str(params.get("max_stim_amp", 1.0)))
        self.bp_am_mid_edit.setText(str(params.get("mid_point", 0.0)))

        self.mult_edit.setText(str(params["multiplier"]))
        self.foffset_edit.setText(str(params["offset"]))

        self.mf1_edit.setText(str(params["max_force_1"]))
        self.mf2_edit.setText(str(params["max_force_2"]))
        self.mf3_edit.setText(str(params["max_force_3"]))
        self.alpha_edit.setText(str(params["alpha"]))
        self.dist_edit.setText(str(params["dist"]))

        self.notch_q_edit.setText(str(params["notch_q"]))
        self.tms_blanking_edit.setText(str(params["tms_blanking_time"]))
        self.bp_low_edit.setText(str(params["bp_low"]))
        self.bp_high_edit.setText(str(params["bp_high"]))
        self.sample_rate_edit.setText(str(params["sample_rate"]))
        self.window_seconds_edit.setText(str(params["window_seconds"]))
        self._applying_preset = False

    def _build_modality_group(self, form, prefix, mode_options, mode_labels, owning_group):
        # One tACS/TI-style modality sub-UI: a Mode radio row (picks among
        # mode_options, e.g. tACS/AM-tACS/FM-tACS/tDCS), a Shape dropdown
        # (Sine/Square/Triangle -- fully decoupled from the Task Generator
        # matrix's own per-trial Mode column now), and Amplitude/Carrier
        # Freq/Carrier Phase/Beat Freq/Beat Phase/Baseline/FM Deviation/Fan
        # In/Fan Out fields, with per-mode field+label gating (see
        # _update_modality_state). Used for tACS itself and each
        # independently-configurable TI wave -- see MODALITY_DEFAULTS/
        # modality_wire_keys for what distinguishes the three instances.
        defaults = MODALITY_DEFAULTS[prefix]
        widgets = {"mode_labels": mode_labels, "owning_group": owning_group,
                   "form": form, "freq_rows_swapped": False}

        mode_row = QHBoxLayout()
        mode_group = QButtonGroup(self)
        mode_group.setExclusive(True)
        for label, value in mode_options:
            radio = QRadioButton(label)
            if value == int(defaults["mode"]):
                radio.setChecked(True)
            mode_group.addButton(radio, value)
            mode_row.addWidget(radio)
        mode_row.addStretch(1)
        mode_group.buttonToggled.connect(
            lambda button, checked, p=prefix: self._on_modality_mode_toggled(p, button, checked))
        form.addRow("Mode:", mode_row)
        widgets["mode_group"] = mode_group

        shape_combo = QComboBox()
        for label, value in SHAPE_OPTIONS:
            shape_combo.addItem(label, value)
        shape_combo.setCurrentIndex(int(defaults["shape"]))
        shape_combo.currentIndexChanged.connect(lambda _index, p=prefix: self._on_modality_field_edited(p))
        form.addRow("Shape:", shape_combo)
        widgets["shape_combo"] = shape_combo

        widgets["amp"] = QLineEdit(defaults["amp"])
        widgets["freq_c"] = QLineEdit(defaults["freq_c"])
        widgets["freq_b"] = QLineEdit(defaults["freq_b"])
        widgets["phi_c"] = QLineEdit(defaults["phi_c"])
        widgets["phi_b"] = QLineEdit(defaults["phi_b"])
        widgets["baseline"] = QLineEdit(defaults["baseline"])
        widgets["baseline"].setToolTip(
            "Baseline added to the output in every mode -- the only nonzero "
            "output in the DC-baseline mode, where it's the whole signal."
        )
        widgets["fm_deviation"] = QLineEdit(defaults["fm_deviation"])
        widgets["fm_deviation"].setToolTip(
            "FM mode only: frequency deviation (Hz) the carrier sweeps "
            "around Carrier Freq, at the rate set by Beat Freq."
        )
        widgets["fan_in"] = QLineEdit(defaults["fan_in"])
        widgets["fan_in"].setToolTip(
            "Duration (seconds) of the amplitude ramp-up at the start of "
            "stimulation. Capped at half the total task duration."
        )
        widgets["fan_out"] = QLineEdit(defaults["fan_out"])
        widgets["fan_out"].setToolTip(
            "Duration (seconds) of the amplitude ramp-down at the end of "
            "stimulation. Capped at half the total task duration."
        )

        # kept as explicit QLabel objects (rather than addRow's plain-string
        # shorthand) so _update_modality_state can retext them per mode
        widgets["freq_c_label"] = QLabel(mode_labels[0]["freq_c"])
        widgets["phi_c_label"] = QLabel(mode_labels[0]["phi_c"])
        widgets["freq_b_label"] = QLabel(mode_labels[0]["freq_b"])
        widgets["phi_b_label"] = QLabel(mode_labels[0]["phi_b"])

        form.addRow("Amplitude:", widgets["amp"])
        form.addRow(widgets["freq_c_label"], widgets["freq_c"])
        form.addRow(widgets["freq_b_label"], widgets["freq_b"])
        form.addRow(widgets["phi_c_label"], widgets["phi_c"])
        form.addRow(widgets["phi_b_label"], widgets["phi_b"])
        form.addRow("Baseline:", widgets["baseline"])
        form.addRow("FM Deviation (Hz):", widgets["fm_deviation"])
        form.addRow("Fan In (s):", widgets["fan_in"])
        form.addRow("Fan Out (s):", widgets["fan_out"])

        for field in ("amp", "freq_c", "freq_b", "phi_c", "phi_b", "baseline", "fm_deviation", "fan_in", "fan_out"):
            widgets[field].textChanged.connect(self._schedule_refresh)
        # hand-editing Freq/Phase deselects the active preset, since its
        # values no longer reflect what's actually configured
        for field in ("freq_c", "freq_b", "phi_c", "phi_b"):
            widgets[field].textChanged.connect(self._on_preset_param_edited)

        self._modality[prefix] = widgets

    def _modality_mode_value(self, prefix):
        checked_id = self._modality[prefix]["mode_group"].checkedId()
        return checked_id if checked_id >= 0 else 0

    def _modality_shape_value(self, prefix):
        return self._modality[prefix]["shape_combo"].currentData()

    def _update_modality_state(self, prefix):
        m = self._modality[prefix]
        mode = self._modality_mode_value(prefix)
        # Only the fields the selected mode actually uses stay editable (see
        # MODALITY_MODE_FIELDS) -- e.g. tDCS/DC baseline only has Baseline;
        # Carrier Freq/Phase are meaningless outside AM/FM modes.
        relevant = MODALITY_MODE_FIELDS.get(mode, set())
        group_on = m["owning_group"].isChecked()
        m["freq_c"].setEnabled(group_on and "freq_c" in relevant)
        m["phi_c"].setEnabled(group_on and "phi_c" in relevant)
        m["freq_b"].setEnabled(group_on and "freq_b" in relevant)
        m["phi_b"].setEnabled(group_on and "phi_b" in relevant)
        m["baseline"].setEnabled(group_on and "baseline" in relevant)
        m["fm_deviation"].setEnabled(group_on and "fm_deviation" in relevant)
        # What each field actually represents changes with mode (e.g.
        # FM-tACS's swapped carrier/modulation wiring, see TACS_MODE_LABELS).
        labels = m["mode_labels"].get(mode, m["mode_labels"][0])
        m["freq_c_label"].setText(labels["freq_c"])
        m["phi_c_label"].setText(labels["phi_c"])
        m["freq_b_label"].setText(labels["freq_b"])
        m["phi_b_label"].setText(labels["phi_b"])
        self._set_freq_rows_swapped(prefix, labels.get("swap_rows", False))
        if prefix in ("sum_sin_0", "sum_sin_1"):
            # unlike tACS/TI, Sum of Sines' amplitude isn't touched by Band
            # Power AM at all (bpModulationAP in plugins/task-gen/widget.cpp
            # only overrides tACS/TI), so it's gated directly here instead of
            # going through _update_amp_gating.
            m["amp"].setEnabled(group_on and "amplitude" in relevant)
        else:
            # Amplitude's enabled state also depends on Band Power AM (and is
            # shared logic across tACS/TI), so it's computed there instead of
            # duplicated here.
            self._update_amp_gating()

    def _set_freq_rows_swapped(self, prefix, swapped):
        # Physically swaps which row (freq_c's or freq_b's) appears first in
        # the form, so a "Carrier ..."-labeled row always sits on top no
        # matter which underlying field it's actually labeling (see
        # TACS_MODE_LABELS' swap_rows) -- purely cosmetic, doesn't touch
        # field values, wire keys, or resolve_fm_terms. Idempotent: no-ops
        # if already in the requested order.
        m = self._modality[prefix]
        if m["freq_rows_swapped"] == swapped:
            return
        form = m["form"]
        row_c, _ = form.getWidgetPosition(m["freq_c_label"])
        row_b, _ = form.getWidgetPosition(m["freq_b_label"])
        lower_row, higher_row = sorted((row_c, row_b))
        # take the higher-indexed row first so taking it doesn't shift the
        # lower row's own index out from under it
        higher_taken = form.takeRow(higher_row)
        lower_taken = form.takeRow(lower_row)
        higher_label, higher_field = higher_taken.labelItem.widget(), higher_taken.fieldItem.widget()
        lower_label, lower_field = lower_taken.labelItem.widget(), lower_taken.fieldItem.widget()
        # re-insert with the two rows' contents swapped
        form.insertRow(lower_row, higher_label, higher_field)
        form.insertRow(higher_row, lower_label, lower_field)
        m["freq_rows_swapped"] = swapped

    def _on_modality_mode_toggled(self, prefix, _button, checked):
        if not checked:
            return
        self._update_modality_state(prefix)
        self._on_preset_param_edited()
        self._schedule_refresh()

    def _on_modality_field_edited(self, prefix):
        # Shape combo changes don't affect any field's enabled state, just
        # need the same refresh/preset-dirty side effects a mode change gets.
        self._on_preset_param_edited()
        self._schedule_refresh()

    def _on_group_tacs_toggled(self, _checked):
        self._update_modality_state("tacs")

    def _on_group_ti_toggled(self, _checked):
        self._update_modality_state("ti_0")
        self._update_modality_state("ti_1")

    def _on_group_sum_sin_toggled(self, _checked):
        self._update_modality_state("sum_sin_0")
        self._update_modality_state("sum_sin_1")

    def _update_amp_gating(self):
        # manual is necessary but not sufficient: turning Band Power AM off
        # shouldn't re-enable an amplitude field whose own Stimulation group
        # is unchecked, or whose current mode doesn't even use Amplitude
        # (e.g. tDCS/DC baseline). (Bug: this used to set manual alone,
        # which fought with the checkable QGroupBox's own auto-disable-
        # children behavior -- toggling BP AM off would force TI/tES
        # Amplitude back to enabled even while TI/tES Stimulation itself
        # was off.) Covers tACS and both TI waves -- bpModulationAP() in
        # plugins/task-gen/widget.cpp overrides all three independently.
        manual = not self.group_bp_am.isChecked()
        for prefix in ("tacs", "ti_0", "ti_1"):
            m = self._modality[prefix]
            relevant = MODALITY_MODE_FIELDS.get(self._modality_mode_value(prefix), set())
            m["amp"].setEnabled(manual and m["owning_group"].isChecked() and "amplitude" in relevant)

    def _on_preset_param_edited(self):
        # a manual edit to one of the preset-controlled fields no longer
        # matches the selected preset, so deselect it. Guarded by
        # _applying_preset so _apply_preset's own setText calls don't
        # immediately undo the selection they just made. Also guarded
        # against self.preset_group not existing yet: building the trial
        # matrix's Mode/Ramp Trigger cell widgets (which wire this same slot
        # to fire on creation) happens before the Presets tab does.
        if self._applying_preset:
            return
        preset_group = getattr(self, "preset_group", None)
        if preset_group is None:
            return
        checked = preset_group.checkedButton()
        if checked is not None:
            preset_group.setExclusive(False)
            checked.setChecked(False)
            preset_group.setExclusive(True)

    # Probing tab: talks to the visualizer plugin's two-way socket
    # (see plugins/visualizer/widget.cpp probeSnapshot/probeLinkChange) to
    # expose task-gen's stim outputs, DAQ/PCIe channels, and the eeg-collector
    # placeholder, and to wire/unwire connections between them.
    VISUALIZER_SOCKET = "/tmp/rtxi-visualizer"

    def _build_probing_tab(self):
        group = QGroupBox()
        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(14)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_probing)
        layout.addWidget(refresh_btn)

        int_to_ext_group = QGroupBox("Stimulation/Task/Force Output")
        int_to_ext_form = self._styled_form(int_to_ext_group)
        self.int_to_ext_src_combo = QComboBox()
        self.int_to_ext_dest_combo = QComboBox()
        int_to_ext_form.addRow("Source (task-gen output):", self.int_to_ext_src_combo)
        int_to_ext_form.addRow("Destination (DAQ/PCIe AO):", self.int_to_ext_dest_combo)
        int_to_ext_connect_btn = QPushButton("Connect")
        int_to_ext_connect_btn.clicked.connect(
            lambda: self._on_probe_connect(self.int_to_ext_src_combo, self.int_to_ext_dest_combo)
        )
        int_to_ext_form.addRow(int_to_ext_connect_btn)
        layout.addWidget(int_to_ext_group)

        ext_to_int_group = QGroupBox("Force Transducer/EEG Processor Input")
        ext_to_int_form = self._styled_form(ext_to_int_group)
        self.ext_to_int_scr_combo = QComboBox()
        self.ext_to_int_dest_combo = QComboBox()
        ext_to_int_form.addRow("Source (DAQ/PCIe AI):", self.ext_to_int_scr_combo)
        ext_to_int_form.addRow("Destination (force-sensor-fz input):", self.ext_to_int_dest_combo)
        ext_to_int_connect_btn = QPushButton("Connect")
        ext_to_int_connect_btn.clicked.connect(
            lambda: self._on_probe_connect(self.ext_to_int_scr_combo, self.ext_to_int_dest_combo)
        )
        ext_to_int_form.addRow(ext_to_int_connect_btn)
        layout.addWidget(ext_to_int_group)

        eeg_data_input_group = QGroupBox("EEG Data Input")
        eeg_data_input_form = self._styled_form(eeg_data_input_group)
        eeg_data_input_form.addRow("LSL Stream Name:", self.eeg_stream_edit)
        layout.addWidget(eeg_data_input_group)

        self.probing_status_label = QLabel("")
        self.probing_status_label.setWordWrap(True)
        layout.addWidget(self.probing_status_label)

        connections_group = QGroupBox("Connections")
        connections_layout = QVBoxLayout(connections_group)
        self.probe_connections_list = QListWidget()
        connections_layout.addWidget(self.probe_connections_list)
        disconnect_btn = QPushButton("Disconnect Selected")
        disconnect_btn.clicked.connect(self._on_probe_disconnect)
        connections_layout.addWidget(disconnect_btn)
        layout.addWidget(connections_group, 1)

        return group

    @staticmethod
    def _probe_entry_label(entry):
        return f'{entry["block_name"]}: {entry["name"]}'

    def _refresh_probing(self):
        response = send_and_receive(self.VISUALIZER_SOCKET, {"command": "probe_snapshot"})
        if response is None:
            self.probing_status_label.setText(
                "Could not reach the visualizer plugin. Is RTXI running?"
            )
            return

        internal_outputs = response.get("internal_outputs", [])
        internal_inputs = response.get("internal_inputs", [])
        external_channels = response.get("external_channels", [])
        connections = response.get("connections", [])

        self.int_to_ext_src_combo.clear()
        for entry in internal_outputs:
            self.int_to_ext_src_combo.addItem(self._probe_entry_label(entry), entry)

        self.int_to_ext_dest_combo.clear()
        for entry in external_channels:
            if entry.get("port_type") == "INPUT":  # AO: usable as a destination
                self.int_to_ext_dest_combo.addItem(self._probe_entry_label(entry), entry)

        self.ext_to_int_scr_combo.clear()
        for entry in external_channels:
            if entry.get("port_type") == "OUTPUT":  # AI: usable as a source
                self.ext_to_int_scr_combo.addItem(self._probe_entry_label(entry), entry)

        self.ext_to_int_dest_combo.clear()
        for entry in internal_inputs:
            if entry.get("available", True):
                self.ext_to_int_dest_combo.addItem(self._probe_entry_label(entry), entry)

        self.probe_connections_list.clear()
        for conn in connections:
            text = (f'{conn["src_block_name"]}:{conn["src_port"]} → '
                    f'{conn["dest_block_name"]}:{conn["dest_port"]}')
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, conn)
            if self._is_visualizer_probe_connection(conn):
                # still shown so it's visible what the scope is monitoring,
                # but _on_probe_disconnect refuses to touch it -- purely a
                # GUI-side guard, not filtered out by the plugin itself
                item.setText(text + "  (visualizer probe — protected)")
                item.setForeground(QColor("gray"))
            elif self._is_eeg_processor_connection(conn):
                # the 32 EEG channels + TTL trigger feeding eeg-processor are
                # the closed-loop signal chain itself, not something to sever
                # from the probing tab -- same GUI-side guard as the
                # visualizer probe connections above
                item.setText(text + "  (eeg-processor pipeline — protected)")
                item.setForeground(QColor("gray"))
            self.probe_connections_list.addItem(item)

    @staticmethod
    def _is_visualizer_probe_connection(conn):
        return (conn.get("src_block_name") == "Visualizer"
                or conn.get("dest_block_name") == "Visualizer")

    @staticmethod
    def _is_eeg_processor_connection(conn):
        return (conn.get("src_block_name") == "eeg-processor"
                or conn.get("dest_block_name") == "eeg-processor")

    def _on_probe_connect(self, src_combo, dest_combo):
        src = src_combo.currentData()
        dest = dest_combo.currentData()
        if src is None or dest is None:
            self.probing_status_label.setText("Select both a source and a destination first.")
            return

        request = {
            "command": "probe_connect",
            "src_block_id": src["block_id"],
            "src_port": src["port"],
            "src_port_type": src["port_type"],
            "dest_block_id": dest["block_id"],
            "dest_port": dest["port"],
        }
        response = send_and_receive(self.VISUALIZER_SOCKET, request)
        if response is None:
            self.probing_status_label.setText("Could not reach the visualizer plugin.")
            return
        if response.get("ok"):
            self.probing_status_label.setText("Connected.")
        else:
            self.probing_status_label.setText(f"Connect failed: {response.get('error', 'unknown error')}")
        self._refresh_probing()

    def _on_probe_disconnect(self):
        item = self.probe_connections_list.currentItem()
        if item is None:
            self.probing_status_label.setText("Select a connection to disconnect first.")
            return

        conn = item.data(Qt.UserRole)
        if self._is_visualizer_probe_connection(conn):
            self.probing_status_label.setText(
                "Visualizer probe connections can't be disconnected from here."
            )
            return
        if self._is_eeg_processor_connection(conn):
            self.probing_status_label.setText(
                "eeg-processor pipeline connections can't be disconnected from here."
            )
            return

        request = {
            "command": "probe_disconnect",
            "src_block_id": conn["src_block_id"],
            "src_port": conn["src_port"],
            "src_port_type": conn["src_port_type"],
            "dest_block_id": conn["dest_block_id"],
            "dest_port": conn["dest_port"],
        }
        response = send_and_receive(self.VISUALIZER_SOCKET, request)
        if response is None:
            self.probing_status_label.setText("Could not reach the visualizer plugin.")
            return
        if response.get("ok"):
            self.probing_status_label.setText("Disconnected.")
        else:
            self.probing_status_label.setText(f"Disconnect failed: {response.get('error', 'unknown error')}")
        self._refresh_probing()

    def _phase_shift_deltas(self, freq, phase_shift):
        # mirrors deltaISISamples() in plugins/task-gen/widget.cpp: a task
        # phase shift is realized by shortening ISI and lengthening FF by
        # the equivalent fraction of one period, so the task segment starts
        # earlier relative to the unshifted cycle. phase_shift is now
        # continuous (any real degree value, not just 0/90/180); delta_isi
        # is always the representative of (phase_shift/360)*period mod
        # period that falls in (-period, 0], so it only ever shortens ISI
        # (never lengthens it) by less than one full period. The two
        # offsets are equal and opposite, so total cycle length (and thus
        # total duration) is unaffected by phase shift.
        if freq <= 0:
            # freq is meaningless for a trial whose Mode is Flat Line (e.g.
            # MC_00's preset), which is the only legitimate reason it'd be
            # 0 -- there's no period to shift a fraction of, so no shift.
            # Without this guard, 1.0/freq raised ZeroDivisionError and the
            # whole preview broke (caught by _refresh_preview's try/except,
            # but showing an error instead of ever rendering the waveform).
            return 0.0, 0.0
        period = 1.0 / freq
        phi = math.fmod(-phase_shift, 360.0)
        if phi < 0:
            phi += 360.0
        delta_isi = -period * phi / 360.0
        return delta_isi, -delta_isi

    def _compute_waveform(self):
        max_force = max(float(self.mf1_edit.text()),
                         float(self.mf2_edit.text()),
                         float(self.mf3_edit.text()))

        trials = self._trial_params()
        if not trials:
            raise ValueError("Number of Trials must be at least 1")

        xs_parts = []
        ys_parts = []
        # one TMS trigger center per trial with ttl_enabled set, in the same
        # local (pre-start-delay) timeline as xs_parts -- see buildTTLArray
        # in plugins/task-gen/widget.cpp: trigger_time is measured from that
        # trial's own (phase-shifted) ISI+IF boundary, i.e. task onset, not
        # from a single global trigger time, so it always tracks that
        # trial's own lengths.
        trigger_centers = []
        t_offset = 0.0
        for trial in trials:
            freq = trial["freq"]
            isi_len = float(trial["isi_len"])
            if_len = float(trial["if_len"])
            task_len = float(trial["task_len"])
            ff_len = float(trial["ff_len"])
            mode = trial["mode"]
            dc = trial["dc_offset"]
            amplitude = trial["amplitude"] * max_force
            ramp_trigger = trial["ramp_trigger"]

            delta_isi, delta_ff = self._phase_shift_deltas(freq, trial["phase_shift"])
            trial_isi = max(isi_len + delta_isi, 0.0)
            trial_ff = max(ff_len + delta_ff, 0.0)
            cycle_len = trial_isi + if_len + task_len + trial_ff
            if cycle_len <= 0:
                raise ValueError("segment lengths must sum to > 0")

            if self.group_tms.isChecked() and trial["ttl_enabled"] != 0:
                # trial_isi already includes delta_isi (the phase shift), so
                # it isn't added again here
                trigger_centers.append(t_offset + trial_isi + if_len + trial["ttl_trigger_offset"])

            # ensure enough resolution to capture sine peaks (>=20 samples/cycle);
            # this runs once per trial (often 20+ of them) on every matrix
            # edit, so the cap is kept low enough to stay responsive
            n_points = max(200, min(2000, int(cycle_len * max(freq, 1) * 20)))
            t = np.linspace(0.0, cycle_len, n_points + 1)
            y = np.zeros_like(t)

            if_mask = (t > trial_isi) & (t <= trial_isi + if_len)
            task_mask = (t > trial_isi + if_len) & (t <= trial_isi + if_len + task_len)
            ff_mask = (t > trial_isi + if_len + task_len) & (t <= cycle_len)

            if ramp_trigger != 0:
                # mirrors buildTestArray's ramp_trigger branch in
                # plugins/task-gen/widget.cpp: IF ramps linearly 0 -> dc,
                # FF ramps linearly dc -> 0, instead of holding flat.
                if if_len > 0:
                    y[if_mask] = dc * max_force * (t[if_mask] - trial_isi) / if_len
                if trial_ff > 0:
                    ff_start = trial_isi + if_len + task_len
                    y[ff_mask] = dc * max_force * (1.0 - (t[ff_mask] - ff_start) / trial_ff)
            else:
                y[if_mask | ff_mask] = dc * max_force

            t_task = t[task_mask] - (trial_isi + if_len)
            phase_rad = 2 * np.pi * freq * t_task
            if mode == 0:
                y[task_mask] = amplitude * np.sin(phase_rad) + dc * max_force
            elif mode == 1:
                y[task_mask] = amplitude * np.sign(np.sin(phase_rad)) + dc * max_force
            elif mode == 2:
                y[task_mask] = (2 * amplitude / np.pi) * np.arcsin(np.sin(phase_rad)) + dc * max_force
            else:
                y[task_mask] = dc * max_force

            xs_parts.append(t + t_offset)
            ys_parts.append(y)
            t_offset += cycle_len

        xs = np.concatenate(xs_parts)
        ys = np.concatenate(ys_parts)

        # flat lead-in for the device's startup delay (see _total_duration),
        # so the preview's x-axis matches actual elapsed time
        start_delay = float(self.start_delay_edit.text())
        n_init_points = max(2, int(start_delay * 10))
        t_init = np.linspace(0.0, start_delay, n_init_points, endpoint=False)
        y_init = np.zeros_like(t_init)

        xs = np.concatenate([t_init, xs + start_delay])
        ys = np.concatenate([y_init, ys])
        trigger_centers = [c + start_delay for c in trigger_centers]

        # flat tail showing the task generator now outputs 0 once the trial
        # sequence ends, rather than going to null/stopping output entirely
        end_delay = float(self.end_delay_edit.text())
        n_tail_points = max(2, int(end_delay * 10))
        t_tail = np.linspace(0.0, end_delay, n_tail_points)
        y_tail = np.zeros_like(t_tail)
        xs = np.concatenate([xs, t_tail + xs[-1]])
        ys = np.concatenate([ys, y_tail])

        total_duration = xs[-1] if len(xs) else 0.0

        sub_data = {}
        if self.group_tacs.isChecked():
            sub_data["tacs"] = (*self._compute_modality_waveform("tacs", total_duration), True)
        else:
            sub_data["tacs"] = (None, None, False)
        if self.group_ti.isChecked():
            # just the sum of the two waves for now (not the two individual
            # Output 0/1 curves), even though the two channels are
            # physically separate electrode pairs that don't actually sum
            # until reaching tissue. Each wave has its own freq_c/freq_b, so
            # they can land on different sample grids -- interpolate wave 1
            # onto wave 0's grid before summing.
            t0, y0 = self._compute_modality_waveform("ti_0", total_duration)
            t1, y1 = self._compute_modality_waveform("ti_1", total_duration)
            if len(t0) and len(t1):
                y_sum = y0 + np.interp(t0, t1, y1)
            else:
                y_sum = np.array([])
            sub_data["ti"] = (t0, y_sum, True)
        else:
            sub_data["ti"] = (None, None, False)
        if self.group_sum_sin.isChecked():
            # unlike TI's sum, this one really is the actual output (see
            # writeoutput(7, sumSinWave0.get() + sumSinWave1.get()) in
            # plugins/task-gen/widget.cpp) -- each wave still gets its own
            # freq_c/freq_b, so interpolate wave 1 onto wave 0's grid the
            # same way before summing.
            t0, y0 = self._compute_modality_waveform("sum_sin_0", total_duration)
            t1, y1 = self._compute_modality_waveform("sum_sin_1", total_duration)
            if len(t0) and len(t1):
                y_sum = y0 + np.interp(t0, t1, y1)
            else:
                y_sum = np.array([])
            sub_data["sum_sin"] = (t0, y_sum, True)
        else:
            sub_data["sum_sin"] = (None, None, False)
        if self.group_tms.isChecked():
            sub_data["tms"] = (*self._compute_tms_pulses(total_duration, trigger_centers), True)
        else:
            sub_data["tms"] = (None, None, False)

        return xs, ys, max_force, sub_data

    def _compute_modality_waveform(self, prefix, total_duration):
        # mirrors GeneratorAM::set_output in gen_AM.cpp / GeneratorTI::
        # set_output in gen_ti.cpp -- now identical state machines, shared by
        # this one method for "tacs"/"ti_0"/"ti_1"/"sum_sin_0"/"sum_sin_1"
        # (Sum of Sines reuses GeneratorAM itself, see sumSinWave0/
        # sumSinWave1 in widget.hpp). Each modality's Shape
        # (Sine/Square/Triangle) is fully decoupled from the Task Generator
        # matrix's per-trial Mode column now (see TACS_SHAPE/TI_SHAPE_0/
        # TI_SHAPE_1 in plugins/task-gen/widget.hpp), and each runs
        # continuously from t=0 (not gated by the trial padding/segment
        # structure the task wave uses), so it's evaluated over the same
        # total timeline rather than per-trial.
        m = self._modality[prefix]
        mode = self._modality_mode_value(prefix)
        shape = self._modality_shape_value(prefix)
        amp = float(m["amp"].text())
        freq_c = float(m["freq_c"].text())
        freq_b = float(m["freq_b"].text())
        phi_c = float(m["phi_c"].text())
        phi_b = float(m["phi_b"].text())
        baseline = float(m["baseline"].text())
        fm_deviation = float(m["fm_deviation"].text())

        if total_duration <= 0:
            return np.array([]), np.array([])

        # ensure enough resolution to resolve the carrier (or beat, if no
        # carrier): a too-low cap here undersamples higher carrier
        # frequencies more than lower ones, aliasing them into similar-
        # looking shapes (e.g. 20 Hz and 70 Hz becoming indistinguishable).
        # Note that at the fully-zoomed-out, whole-task view, a min/max
        # (peak) downsample of any well-resolved carrier collapses to the
        # same freq_b envelope regardless of carrier rate -- this raises
        # the ceiling on what's actually sampled, but seeing individual
        # carrier cycles still requires zooming into a sub-second window.
        # The plot's clipToView/downsampling keep the common (low-frequency
        # carrier) case affordable at a flat point cap, but that cap alone
        # would badly undersample a fast carrier over a long total duration
        # -- e.g. Sum of Sines' ~1 kHz default carriers over an 800s task
        # landing below 1 sample/cycle at a 200K-point cap. min_points_for_nyquist
        # is a per-curve floor (see MODALITY_PREVIEW_MIN_SAMPLES_PER_CYCLE)
        # that overrides the flat cap only for curves that actually need it,
        # so cheap low-frequency curves stay cheap.
        rate_hz = max(freq_c, freq_b, 1.0)
        ideal_points = int(total_duration * rate_hz * MODALITY_PREVIEW_OVERSAMPLE)
        n_points = max(400, min(MODALITY_PREVIEW_POINT_CAP, ideal_points))
        min_points_for_nyquist = int(total_duration * rate_hz * MODALITY_PREVIEW_MIN_SAMPLES_PER_CYCLE)
        n_points = max(n_points, min_points_for_nyquist)
        t = np.linspace(0.0, total_duration, n_points + 1)

        phi_b_rad = phi_b * np.pi / 180.0

        def shaped(phase):
            if shape == 0:
                return np.sin(phase)
            elif shape == 1:
                return np.sign(np.sin(phase))
            elif shape == 2:
                return (2.0 / np.pi) * np.arcsin(np.sin(phase))
            return np.zeros_like(t)

        if mode == 0:
            # tACS/TI: Beat Freq/Phase are the stimulation frequency/phase
            # directly, no carrier involved
            phase = 2 * np.pi * freq_b * t + phi_b_rad
            y = amp * shaped(phase) + baseline
        elif mode == 1:
            # AM-tACS/AM-TI: carrier amplitude-modulated by an envelope at
            # Beat Freq
            carrier = np.sin(2 * np.pi * freq_c * t + phi_c)
            if shape == 0:
                mod = np.cos(2 * np.pi * (freq_b / 2) * t - np.pi / 4 + phi_b_rad)
            elif shape == 1:
                beat = np.sin(2 * np.pi * freq_b * t + phi_b_rad)
                mod = np.where(beat >= 0.0, 1.0, 0.0)
            elif shape == 2:
                mod = (2.0 / np.pi) * np.arcsin(np.cos(2 * np.pi * (freq_b / 2) * t - np.pi / 4 + phi_b_rad))
            else:
                mod = np.zeros_like(t)
            y = amp * carrier * mod + baseline
        elif mode == 2:
            # FM-tACS/FM-TI/FM Sum of Sines: carrier frequency swept +/- FM
            # Deviation at the modulation rate. resolve_fm_terms is the one
            # place that knows tACS/TI's carrier-modulation role swap (see
            # its own docstring/comments); this preview and _on_update's
            # outgoing socket payload both call it, so they can't drift out
            # of sync with each other the way two separate implementations
            # did before.
            carrier_freq, mod_freq, carrier_phi, mod_phi_rad = resolve_fm_terms(
                prefix, freq_c, freq_b, phi_c, phi_b)
            # TI-only fix (see GeneratorTI::set_output in
            # plugins/task-gen/gen_ti.cpp): each TI wave's FM sweep is
            # shifted entirely to one side of its own carrier instead of
            # straddling it, so the two TI carriers (wave 0 swept up, wave 1
            # swept down) never cross mid-sweep -- hardcoded per-wave in
            # initStimulus() (tiWave0.init(..., 1.0) / tiWave1.init(...,
            # -1.0)), not a user-facing parameter. tACS/Sum of Sines still
            # use GeneratorAM's original unshifted formula (gen_AM.cpp
            # wasn't touched by this fix).
            if prefix in ("ti_0", "ti_1"):
                fm_sign = 1.0 if prefix == "ti_0" else -1.0
                freq_shift = fm_sign * fm_deviation
            else:
                fm_sign = 1.0
                freq_shift = 0.0
            if mod_freq != 0.0:
                phase_dev = fm_sign * (fm_deviation / mod_freq) * np.sin(2 * np.pi * mod_freq * t + np.pi / 2 + mod_phi_rad)
            else:
                phase_dev = np.zeros_like(t)
            carrier_phase = 2 * np.pi * (carrier_freq + freq_shift) * t + carrier_phi + phase_dev
            y = amp * shaped(carrier_phase) + baseline
        elif mode == 3:
            # tDCS/DC baseline: constant baseline, no waveform/amplitude/
            # carrier involved
            y = np.full_like(t, baseline)
        else:
            y = np.zeros_like(t)

        y = y * self._fade_envelope(t, total_duration, float(m["fan_in"].text()), float(m["fan_out"].text()))

        return t, y

    def _fade_envelope(self, t, total_duration, fan_in, fan_out):
        # mirrors GeneratorAM::get/GeneratorTI::get's envelope in
        # gen_AM.cpp/gen_ti.cpp: a linear ramp up over the first fan_in
        # seconds and down over the last fan_out seconds, each independently
        # capped at half the total duration so the two ramps never overlap
        # on short tasks.
        fade_in_len = min(fan_in, total_duration / 2.0)
        fade_out_len = min(fan_out, total_duration / 2.0)
        fade_in = (t / fade_in_len) if fade_in_len > 0.0 else np.ones_like(t)
        fade_out = ((total_duration - t) / fade_out_len) if fade_out_len > 0.0 else np.ones_like(t)
        return np.clip(np.minimum(fade_in, fade_out), 0.0, 1.0)

    def _compute_tms_pulses(self, total_duration, trigger_centers):
        # mirrors GeneratorTTL::set_output in plugins/task-gen/gen_TTL.cpp:
        # one fixed-width trigger pulse per trial. The width is m_ttc_duration
        # (0.01s), hardcoded in the generator regardless of dt/other params.
        if total_duration <= 0 or not trigger_centers:
            return np.array([]), np.array([])

        pulse_width = 0.01
        rate_hz = 2000.0
        n_points = max(400, min(4_000_000, int(total_duration * rate_hz)))
        t = np.linspace(0.0, total_duration, n_points + 1)
        y = np.zeros_like(t)
        for center in trigger_centers:
            y[(t >= center) & (t <= center + pulse_width)] = 5.0
        return t, y

    def _refresh_preview(self):
        try:
            xs, ys, max_force, sub_data = self._compute_waveform()
        except (ValueError, ZeroDivisionError) as e:
            self.preview.set_data([], [], error=f"Invalid parameters: {e}")
            return
        y_hi = max_force / 2
        y_lo = min(0.0, float(np.min(ys)))
        self.preview.set_data(xs, ys, y_range=(y_lo, y_hi), sub_data=sub_data)

    def _schedule_refresh(self):
        # restarts the debounce timer on every keystroke, so the actual
        # recompute/redraw only runs once typing pauses
        self._preview_debounce.start()

    def _on_startup(self):
        self._on_update()
        # unlike task-gen/eeg-collector/eeg-processor, which stay paused
        # until the user explicitly starts a trial sequence (see
        # _on_unpause_task), the force sensor should be live from app
        # launch so its readings are already streaming for monitoring/
        # calibration -- it doesn't need to wait for "Start Experiment".
        send_to_socket("/tmp/rtxi-force-sensor-fz", {"command": "unpause"})

    def _on_update(self):
        # mirrors gen_test.cpp: PAUSE freezes output, so freeze the playhead
        self._playhead_timer.stop()
        try:
            max_force_1 = float(self.mf1_edit.text())
            max_force_2 = float(self.mf2_edit.text())
            max_force_3 = float(self.mf3_edit.text())
            alpha       = float(self.alpha_edit.text())
            dist        = float(self.dist_edit.text())
            multiplier  = float(self.mult_edit.text())
            foffset     = float(self.foffset_edit.text())
            start_delay = float(self.start_delay_edit.text())
            end_delay = float(self.end_delay_edit.text())
            # also validates every field in each modality group parses as a
            # float before anything is sent over the socket -- the plugin's
            # own parser (std::stod) has no error handling for bad input
            tacs_params = self._collect_modality_params("tacs")
            ti0_params = self._collect_modality_params("ti_0")
            ti1_params = self._collect_modality_params("ti_1")
            sum_sin0_params = self._collect_modality_params("sum_sin_0")
            sum_sin1_params = self._collect_modality_params("sum_sin_1")
            gain_func = self.bp_am_gain_func_combo.currentData()
            k_value = float(self.bp_am_k_edit.text())
            min_stim_amp = float(self.bp_am_min_edit.text())
            max_stim_amp = float(self.bp_am_max_edit.text())
            mid_point = float(self.bp_am_mid_edit.text())
            notch_q = float(self.notch_q_edit.text())
            tms_blanking_time = float(self.tms_blanking_edit.text())
            bp_low = float(self.bp_low_edit.text())
            bp_high = float(self.bp_high_edit.text())
            sample_rate = float(self.sample_rate_edit.text())
            window_seconds = float(self.window_seconds_edit.text())
            # validates every matrix cell parses (mode/ramp_trigger as int,
            # freq/amplitude/dc_offset as float, lengths as int) before
            # anything is sent over the socket -- the plugin's own parser
            # (std::stoull/std::stod) has no error handling for bad input
            trials = self._trial_params()
            if not trials:
                raise ValueError("Number of Trials must be at least 1")
            isi_len_trial0 = trials[0]["isi_len"]
        except ValueError as e:
            print(f"[gui] invalid input: {e}")
            return

        # an unchecked Stimulation group zeroes every param it owns, rather
        # than leaving whatever was last typed in its (now-disabled) fields,
        # so that stim doesn't actually fire. TTL Enabled is per-trial now,
        # so the group checkbox acts as a master override forcing every
        # trial's TTL off, regardless of what the matrix's own column says.
        tms_master_enabled = 1 if self.group_tms.isChecked() else 0
        if self.group_tms.isChecked():
            ttl_enabled_str = self._matrix_column_string(self.tms_matrix, TMS_SEQ_COLUMNS, TTL_ENABLED_COL)
        else:
            ttl_enabled_str = ",".join(["0"] * len(trials))
        tacs_keys = modality_wire_keys("tacs")
        if not self.group_tacs.isChecked():
            for field in ("amp", "freq_c", "freq_b", "phi_c", "phi_b", "baseline", "fm_deviation"):
                tacs_params[tacs_keys[field]] = 0.0
        elif tacs_params[tacs_keys["mode"]] == 2:
            apply_fm_wire_swap("tacs", tacs_params, tacs_keys)
        if not self.group_ti.isChecked():
            for prefix, p in (("ti_0", ti0_params), ("ti_1", ti1_params)):
                keys = modality_wire_keys(prefix)
                for field in ("amp", "freq_c", "freq_b", "phi_c", "phi_b", "baseline", "fm_deviation"):
                    p[keys[field]] = 0.0
        else:
            for prefix, p in (("ti_0", ti0_params), ("ti_1", ti1_params)):
                keys = modality_wire_keys(prefix)
                if p[keys["mode"]] == 2:
                    apply_fm_wire_swap(prefix, p, keys)
        if not self.group_sum_sin.isChecked():
            for prefix, p in (("sum_sin_0", sum_sin0_params), ("sum_sin_1", sum_sin1_params)):
                keys = modality_wire_keys(prefix)
                for field in ("amp", "freq_c", "freq_b", "phi_c", "phi_b", "baseline", "fm_deviation"):
                    p[keys[field]] = 0.0
        else:
            for prefix, p in (("sum_sin_0", sum_sin0_params), ("sum_sin_1", sum_sin1_params)):
                keys = modality_wire_keys(prefix)
                if p[keys["mode"]] == 2:
                    apply_fm_wire_swap(prefix, p, keys)
        bp_am_trigger = 1 if self.group_bp_am.isChecked() else 0

        task_gen_payload = {
            "num_trials":  len(trials),
            "mode":        self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, MODE_COL),
            "freq":        self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, FREQ_COL),
            "isi_len":     self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, ISI_COL),
            "if_len":      self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, IF_COL),
            "task_len":    self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, TASK_COL),
            "ff_len":      self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, FF_COL),
            "amplitude":   self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, AMP_COL),
            "dc_offset":   self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, DC_COL),
            "ramp_trigger": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, RAMP_COL),
            "phase_shifts": self._matrix_column_string(self.trial_matrix, TASK_SEQ_COLUMNS, PHASE_COL),
            "max_force_1": max_force_1,
            "max_force_2": max_force_2,
            "max_force_3": max_force_3,
            "alpha":       alpha,
            "dist":        dist,
            "start_delay": start_delay,
            "end_delay": end_delay,
            "ttl_trigger_offset": self._matrix_column_string(self.tms_matrix, TMS_SEQ_COLUMNS, TTL_OFFSET_COL),
            "ttl_enabled": ttl_enabled_str,
            "bp_am_trigger": bp_am_trigger,
            "gain_func": gain_func,
            "k_value": k_value,
            "min_stim_amp": min_stim_amp,
            "max_stim_amp": max_stim_amp,
            "mid_point": mid_point,
        }
        task_gen_payload.update(tacs_params)
        task_gen_payload.update(ti0_params)
        task_gen_payload.update(ti1_params)
        task_gen_payload.update(sum_sin0_params)
        task_gen_payload.update(sum_sin1_params)
        send_to_socket("/tmp/rtxi-task-gen", task_gen_payload)

        send_to_socket("/tmp/rtxi-force-sensor-fz", {
            "multiplier": multiplier,
            "offset":     foffset,
        })

        send_to_socket("/tmp/rtxi-eeg-collector", {
            "name": self.eeg_stream_edit.text().strip(),
        })

        ti0_keys = modality_wire_keys("ti_0")
        ti1_keys = modality_wire_keys("ti_1")
        send_to_socket("/tmp/rtxi-eeg-processor", {
            "use_tacs":  1 if self.group_tacs.isChecked() else 0,
            "use_tis":   1 if self.group_ti.isChecked() else 0,
            "use_tms":   tms_master_enabled,
            "tacs_freq": tacs_params[tacs_keys["freq_b"]],
            "tis_freq1": ti0_params[ti0_keys["freq_b"]],
            "tis_freq2": ti1_params[ti1_keys["freq_b"]],
            "notch_q": notch_q,
            "tms_blanking_time": tms_blanking_time,
            "bp_low": bp_low,
            "bp_high": bp_high,
            "sample_rate": sample_rate,
            "window_seconds": window_seconds,
            "calibration_window": start_delay + isi_len_trial0,
        })

        send_to_socket("/tmp/rtxi-visualizer", {
            "command":     "auto_configure",
            "max_force_1": max_force_1,
            "max_force_2": max_force_2,
            "max_force_3": max_force_3,
            "alpha":       alpha,
            "dist":        dist,
        })

    def _on_show_display(self):
        send_to_socket("/tmp/rtxi-visualizer", {"command": "show_graph"})

    def _total_duration(self):
        # phase shift only trades length between ISI and FF (see
        # _phase_shift_deltas), so cycle length and thus total duration
        # don't depend on the phase sequence itself, only on each trial's
        # own isi/if/task/ff length.
        init = float(self.start_delay_edit.text())
        tail = float(self.end_delay_edit.text())
        total_cycles = sum(
            t["isi_len"] + t["if_len"] + t["task_len"] + t["ff_len"]
            for t in self._trial_params()
        )
        return init + total_cycles + tail

    def _tick_playhead(self):
        # measured against a fixed monotonic start time rather than
        # accumulated in fixed PLAYHEAD_INTERVAL_MS steps -- the QTimer only
        # guarantees it fires *no sooner* than the interval, so under any
        # scheduling jitter (GIL contention, a busy event loop, etc.) ticks
        # arrive late; accumulating a fixed step per tick then permanently
        # underestimates elapsed time and the playhead drifts further behind
        # real elapsed time (and RTXI's own real-time clock) the longer it runs
        self._elapsed = time.monotonic() - self._playhead_start
        if self._total_duration_s is not None and self._elapsed >= self._total_duration_s:
            self._elapsed = self._total_duration_s
            self._playhead_timer.stop()
        self.preview.set_playhead(self._elapsed)

    def _on_unpause_task(self):
        self._on_update()
        send_to_socket("/tmp/rtxi-force-sensor-fz", {"command": "unpause"})
        send_to_socket("/tmp/rtxi-task-gen", {"command": "unpause"})
        send_to_socket("/tmp/rtxi-eeg-collector", {"command": "unpause"})
        send_to_socket("/tmp/rtxi-eeg-processor", {"command": "unpause"})

        # mirrors gen_test.cpp: UNPAUSE calls initStimulus(), which restarts
        # the trial sequence from index 0 every time
        #
        # the playhead starts at -5 rather than 0 and counts up to match the
        # real 5s startup delay in gen_TTL.cpp/gen_AM.cpp/gen_ti.cpp/
        # gen_test.cpp (their index starts at -5.0/dt, so real stim output
        # doesn't begin until 5 real seconds after unpause) -- pushing
        # _playhead_start 5s into the future makes time.monotonic() -
        # _playhead_start start at -5.0 and reach 0 exactly when real
        # stimulation does, with no separate display-time offset needed
        self._elapsed = -5.0
        self._playhead_start = time.monotonic() + 5.0
        try:
            self._total_duration_s = self._total_duration()
        except (ValueError, ZeroDivisionError):
            self._total_duration_s = None
        self.preview.set_playhead(-5.0)
        self._playhead_timer.start()

    def _on_pause_task(self):
        send_to_socket("/tmp/rtxi-force-sensor-fz", {"command": "pause"})
        send_to_socket("/tmp/rtxi-task-gen", {"command": "pause"})
        send_to_socket("/tmp/rtxi-eeg-collector", {"command": "pause"})
        send_to_socket("/tmp/rtxi-eeg-processor", {"command": "pause"})

        # PAUSE freezes real output, so just snap the preview playhead to
        # the end rather than leaving it wherever it was ticking.
        self._playhead_timer.stop()
        try:
            self._elapsed = self._total_duration()
        except (ValueError, ZeroDivisionError):
            pass
        self.preview.set_playhead(self._elapsed)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    # anchor to the screen's available geometry before showing: showMaximized()
    # alone can otherwise maximize against a stale/default geometry, leaving the
    # window partially off-screen and undraggable on some X11/GNOME sessions
    win.setGeometry(app.primaryScreen().availableGeometry())
    win.show()
    win.showMaximized()
    sys.exit(app.exec_())

"""
SENTINELVOICE
Adaptive Noise Reduction and Communication Quality Monitoring Prototype

This is a prototype demonstration application. All signal data is generated
and processed internally using numpy for demonstration purposes. Noise and
quality values shown are estimates derived from the simulated signal and
are not calibrated real-world measurements. This program does not use any
machine learning / AI model; "adaptive signal processing" refers to a
conventional, explainable filtering technique.

Requires: PySide6, pyqtgraph, numpy, pyserial
"""

import random
import sys
from collections import deque
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    import serial
except ImportError:
    serial = None


# =============================================================================
# CONFIGURATION
# =============================================================================
# ESP8266 hardware status unit connection settings.
# The COM port will vary depending on the computer. Change ESP_PORT to match
# the port shown for your ESP8266 in Device Manager / system port list.
ESP_PORT = "COM11"        # e.g. "COM10", "COM11", "/dev/ttyUSB0"
ESP_BAUDRATE = 115200

WINDOW_SAMPLES = 250        # samples shown per waveform frame
UPDATE_INTERVAL_MS = 100    # GUI / signal refresh interval
HISTORY_LENGTH = 80         # points retained in the noise history graph
MIN_STATE_HOLD_TICKS = 12   # minimum ticks before another state transition
MAX_TIMELINE_EVENTS = 10    # maximum rows kept in the event timeline

# Colour palette (restrained, professional)
COLOR_BG = "#f4f5f7"
COLOR_PANEL = "#ffffff"
COLOR_HEADER = "#1f2937"
COLOR_TEXT = "#1f2937"
COLOR_SUBTEXT = "#6b7280"
COLOR_BLUE = "#2563eb"
COLOR_GREEN = "#16a34a"
COLOR_ORANGE = "#d97706"
COLOR_RED = "#dc2626"
COLOR_BORDER = "#e5e7eb"

STATE_START = "START"
STATE_MONITORING = "MONITORING"
STATE_HIGH_NOISE = "HIGH_NOISE"
STATE_PROCESSING = "PROCESSING"
STATE_IMPROVED = "IMPROVED"
STATE_PAUSED = "PAUSED"

# Mapping of internal states to the exact serial command strings expected
# by the ESP8266 firmware.
SERIAL_COMMANDS = {
    STATE_START: "START",
    STATE_MONITORING: "MONITORING",
    STATE_HIGH_NOISE: "HIGH",
    STATE_PROCESSING: "PROCESSING",
    STATE_IMPROVED: "IMPROVED",
    STATE_PAUSED: "PAUSED",
}


# =============================================================================
# SIGNAL GENERATION AND PROCESSING
# =============================================================================
class SignalEngine:
    """
    Generates a simulated communication signal and applies a simple,
    explainable noise reduction technique (moving-average low-pass
    filtering). This is conventional signal processing, not an AI model.
    """

    def __init__(self, sample_rate=WINDOW_SAMPLES):
        self.sample_rate = sample_rate
        self.phase = 0.0
        # Noise intensity factor drifts slowly over time and occasionally
        # spikes to simulate a changing, realistic noise environment.
        self.noise_factor = 0.3
        self.noise_direction = 1

    def _voice_like_component(self, t):
        # A small set of low-frequency sine waves with a slowly varying
        # amplitude envelope approximates the shape of a speech signal.
        envelope = 0.6 + 0.4 * np.sin(0.05 * t)
        voice = (
            0.6 * np.sin(2 * np.pi * 1.2 * t)
            + 0.3 * np.sin(2 * np.pi * 2.6 * t + 0.5)
            + 0.15 * np.sin(2 * np.pi * 4.1 * t + 1.1)
        )
        return envelope * voice

    def _interference_component(self, t):
        # Higher-frequency sinusoidal interference, e.g. electrical /
        # channel interference riding on top of the voice-like signal.
        return 0.25 * np.sin(2 * np.pi * 18.0 * t)

    def _update_noise_factor(self):
        # Slow drift within bounds, with a small chance of a noise burst.
        self.noise_factor += self.noise_direction * 0.01
        if self.noise_factor > 0.9 or self.noise_factor < 0.15:
            self.noise_direction *= -1
        if random.random() < 0.015:
            self.noise_factor = min(1.0, self.noise_factor + 0.45)

    def generate_window(self):
        """Generate one frame of raw signal, processed signal, and the
        underlying voice-like reference used for metric calculation."""
        self._update_noise_factor()

        t = (self.phase + np.arange(self.sample_rate)) / self.sample_rate
        self.phase += self.sample_rate * (UPDATE_INTERVAL_MS / 1000.0)

        voice_reference = self._voice_like_component(t)
        interference = self._interference_component(t)
        gaussian_noise = np.random.normal(0, self.noise_factor * 0.35, size=t.shape)

        raw_signal = voice_reference + interference + gaussian_noise

        # --- Noise Reduction Processing (Adaptive Signal Processing) -----
        # A moving-average filter smooths rapid fluctuations (noise and
        # interference) while preserving the slower voice-like waveform.
        window_size = 7
        kernel = np.ones(window_size) / window_size
        processed_signal = np.convolve(raw_signal, kernel, mode="same")

        return raw_signal, processed_signal, voice_reference

    def compute_metrics(self, raw_signal, processed_signal, voice_reference):
        """Estimate noise level, SNR, and noise reduction from the
        simulated signal. Values are illustrative estimates, not
        calibrated real-world measurements."""
        raw_noise_energy = float(np.mean((raw_signal - voice_reference) ** 2))
        processed_noise_energy = float(np.mean((processed_signal - voice_reference) ** 2))
        signal_energy = float(np.mean(voice_reference ** 2)) + 1e-9

        snr_before = 10 * np.log10(signal_energy / (raw_noise_energy + 1e-9))
        snr_after = 10 * np.log10(signal_energy / (processed_noise_energy + 1e-9))

        # Illustrative noise-level scale (dB-like), not a calibrated SPL value.
        estimated_noise_db = 38 + min(52, raw_noise_energy * 130)
        estimated_noise_db_after = 38 + min(52, processed_noise_energy * 130)

        if raw_noise_energy > 1e-9:
            noise_reduction_pct = max(
                0.0,
                min(90.0, (raw_noise_energy - processed_noise_energy) / raw_noise_energy * 100),
            )
        else:
            noise_reduction_pct = 0.0

        return {
            "noise_db_before": estimated_noise_db,
            "noise_db_after": estimated_noise_db_after,
            "snr_before": snr_before,
            "snr_after": snr_after,
            "noise_reduction_pct": noise_reduction_pct,
        }


# =============================================================================
# SERIAL COMMUNICATION (OPTIONAL, NON-BLOCKING, FAULT-TOLERANT)
# =============================================================================
class SerialManager:
    """
    Optional, non-blocking serial link to an ESP8266 hardware status unit.
    The dashboard must remain fully functional if the ESP8266 is absent
    or the connection fails at any point.
    """

    def __init__(self, port=ESP_PORT, baudrate=ESP_BAUDRATE):
        self.port = port
        self.baudrate = baudrate
        self.connection = None
        self.connected = False
        self._last_command = None
        self._connect()

    def _connect(self):
        if serial is None:
            self.connected = False
            return
        try:
            self.connection = serial.Serial(self.port, self.baudrate, timeout=1)
            self.connected = True
        except Exception:
            self.connection = None
            self.connected = False

    def send_command(self, command):
        """Send a newline-terminated command, only when it changes, so the
        serial port is never flooded."""
        if not self.connected or self.connection is None:
            return
        if command == self._last_command:
            return
        try:
            self.connection.write((command + "\n").encode("utf-8"))
            self._last_command = command
        except Exception:
            self.connected = False
            self.connection = None

    def close(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass
        self.connection = None
        self.connected = False


# =============================================================================
# SMALL REUSABLE UI HELPERS
# =============================================================================
def make_panel_frame():
    frame = QFrame()
    frame.setStyleSheet(
        f"""
        QFrame {{
            background-color: {COLOR_PANEL};
            border: 1px solid {COLOR_BORDER};
            border-radius: 4px;
        }}
        """
    )
    return frame


def make_title_label(text, size=11, bold=True, color=COLOR_TEXT):
    label = QLabel(text)
    font = QFont()
    font.setPointSize(size)
    font.setBold(bold)
    label.setFont(font)
    label.setStyleSheet(f"color: {color}; border: none;")
    return label


def make_subtext_label(text, size=9):
    label = QLabel(text)
    font = QFont()
    font.setPointSize(size)
    label.setFont(font)
    label.setStyleSheet(f"color: {COLOR_SUBTEXT}; border: none;")
    return label


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================
class SentinelVoiceDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SentinelVoice - Adaptive Noise Reduction Monitor")
        self.resize(1280, 860)
        self.setStyleSheet(f"background-color: {COLOR_BG};")

        # --- Core engines -----------------------------------------------
        self.signal_engine = SignalEngine()
        self.serial_manager = SerialManager()

        # --- Runtime state -------------------------------------------------
        self.monitoring_active = False
        self.system_state = STATE_START
        self.ticks_in_state = 0
        self.noise_history_raw = deque(maxlen=HISTORY_LENGTH)
        self.noise_history_processed = deque(maxlen=HISTORY_LENGTH)
        self.history_x = deque(maxlen=HISTORY_LENGTH)
        self._history_counter = 0
        self.last_metrics = None

        self._build_ui()
        self._update_esp_status_label()

        # Timer drives all live updates; never a blocking loop.
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_tick)
        self.timer.start(UPDATE_INTERVAL_MS)

        # Startup behaviour: connect to ESP8266, send START, do not begin
        # monitoring automatically.
        self.serial_manager.send_command(SERIAL_COMMANDS[STATE_START])
        self._add_event("System initialised")

    # ------------------------------------------------------------------
    # UI CONSTRUCTION
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(12)

        root_layout.addWidget(self._build_header())
        root_layout.addWidget(self._build_signal_section())
        root_layout.addWidget(self._build_metrics_section())
        root_layout.addWidget(self._build_history_section())
        root_layout.addWidget(self._build_pipeline_section())
        root_layout.addWidget(self._build_timeline_section(), stretch=1)
        root_layout.addWidget(self._build_control_panel())

    # ---------------------------- HEADER -------------------------------
    def _build_header(self):
        header = QFrame()
        header.setStyleSheet(f"background-color: {COLOR_HEADER}; border-radius: 4px;")
        header.setFixedHeight(72)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 8, 18, 8)

        title_box = QVBoxLayout()
        title = QLabel("SENTINELVOICE")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setStyleSheet("color: #ffffff;")

        subtitle = QLabel("Adaptive Noise Reduction and Communication Quality Monitoring")
        subtitle_font = QFont()
        subtitle_font.setPointSize(9)
        subtitle.setFont(subtitle_font)
        subtitle.setStyleSheet("color: #cbd5e1;")

        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        layout.addLayout(title_box)
        layout.addStretch(1)

        status_box = QVBoxLayout()
        status_box.setAlignment(Qt.AlignRight)
        active_label = QLabel("SYSTEM ACTIVE")
        active_font = QFont()
        active_font.setPointSize(10)
        active_font.setBold(True)
        active_label.setFont(active_font)
        active_label.setStyleSheet(f"color: {COLOR_GREEN};")
        active_label.setAlignment(Qt.AlignRight)

        proto_label = QLabel("Prototype Demonstration")
        proto_font = QFont()
        proto_font.setPointSize(9)
        proto_label.setFont(proto_font)
        proto_label.setStyleSheet("color: #cbd5e1;")
        proto_label.setAlignment(Qt.AlignRight)

        status_box.addWidget(active_label)
        status_box.addWidget(proto_label)
        layout.addLayout(status_box)

        return header

    # -------------------------- SIGNAL SECTION --------------------------
    def _build_signal_section(self):
        container = QFrame()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "#374151")

        # Raw signal plot
        raw_panel = make_panel_frame()
        raw_layout = QVBoxLayout(raw_panel)
        raw_layout.setContentsMargins(12, 10, 12, 10)
        raw_layout.addWidget(make_title_label("RAW AUDIO SIGNAL"))
        raw_layout.addWidget(make_subtext_label("Before Processing"))
        self.raw_plot = pg.PlotWidget()
        self.raw_plot.showGrid(x=False, y=True, alpha=0.2)
        self.raw_plot.setLabel("left", "Amplitude")
        self.raw_plot.setLabel("bottom", "Time")
        self.raw_plot.setYRange(-2, 2)
        self.raw_curve = self.raw_plot.plot(pen=pg.mkPen(COLOR_RED, width=1))
        raw_layout.addWidget(self.raw_plot)
        layout.addWidget(raw_panel)

        # Filtered signal plot
        filtered_panel = make_panel_frame()
        filtered_layout = QVBoxLayout(filtered_panel)
        filtered_layout.setContentsMargins(12, 10, 12, 10)
        filtered_layout.addWidget(make_title_label("FILTERED AUDIO SIGNAL"))
        filtered_layout.addWidget(make_subtext_label("After Processing"))
        self.filtered_plot = pg.PlotWidget()
        self.filtered_plot.showGrid(x=False, y=True, alpha=0.2)
        self.filtered_plot.setLabel("left", "Amplitude")
        self.filtered_plot.setLabel("bottom", "Time")
        self.filtered_plot.setYRange(-2, 2)
        self.filtered_curve = self.filtered_plot.plot(pen=pg.mkPen(COLOR_BLUE, width=1))
        filtered_layout.addWidget(self.filtered_plot)
        layout.addWidget(filtered_panel)

        container.setMinimumHeight(220)
        return container

    # ------------------------- METRICS SECTION --------------------------
    def _build_metrics_section(self):
        container = QFrame()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # Metric 1: Estimated Noise Level
        panel1 = make_panel_frame()
        l1 = QVBoxLayout(panel1)
        l1.setContentsMargins(12, 10, 12, 10)
        l1.addWidget(make_title_label("ESTIMATED NOISE LEVEL", size=10))
        self.noise_level_value_label = make_title_label("-- dB", size=16, color=COLOR_BLUE)
        l1.addWidget(self.noise_level_value_label)
        self.noise_level_bar = QProgressBar()
        self.noise_level_bar.setRange(0, 100)
        self.noise_level_bar.setTextVisible(False)
        self.noise_level_bar.setFixedHeight(8)
        l1.addWidget(self.noise_level_bar)
        layout.addWidget(panel1)

        # Metric 2: Estimated Noise Reduction
        panel2 = make_panel_frame()
        l2 = QVBoxLayout(panel2)
        l2.setContentsMargins(12, 10, 12, 10)
        l2.addWidget(make_title_label("ESTIMATED NOISE REDUCTION", size=10))
        self.noise_reduction_value_label = make_title_label("-- %", size=16, color=COLOR_GREEN)
        l2.addWidget(self.noise_reduction_value_label)
        self.noise_reduction_bar = QProgressBar()
        self.noise_reduction_bar.setRange(0, 100)
        self.noise_reduction_bar.setTextVisible(False)
        self.noise_reduction_bar.setFixedHeight(8)
        l2.addWidget(self.noise_reduction_bar)
        layout.addWidget(panel2)

        # Metric 3: Communication Quality
        panel3 = make_panel_frame()
        l3 = QVBoxLayout(panel3)
        l3.setContentsMargins(12, 10, 12, 10)
        l3.addWidget(make_title_label("COMMUNICATION QUALITY", size=10))
        row = QHBoxLayout()
        before_box = QVBoxLayout()
        before_box.addWidget(make_subtext_label("Before"))
        self.quality_before_label = make_title_label("--", size=12, color=COLOR_ORANGE)
        before_box.addWidget(self.quality_before_label)
        after_box = QVBoxLayout()
        after_box.addWidget(make_subtext_label("After"))
        self.quality_after_label = make_title_label("--", size=12, color=COLOR_GREEN)
        after_box.addWidget(self.quality_after_label)
        row.addLayout(before_box)
        row.addLayout(after_box)
        l3.addLayout(row)
        layout.addWidget(panel3)

        # Metric 4: Signal-to-Noise Ratio
        panel4 = make_panel_frame()
        l4 = QVBoxLayout(panel4)
        l4.setContentsMargins(12, 10, 12, 10)
        l4.addWidget(make_title_label("SIGNAL-TO-NOISE RATIO", size=10))
        self.snr_before_label = make_subtext_label("Before Processing: -- dB", size=10)
        self.snr_after_label = make_subtext_label("After Processing: -- dB", size=10)
        l4.addWidget(self.snr_before_label)
        l4.addWidget(self.snr_after_label)
        layout.addWidget(panel4)

        return container

    # ------------------------- HISTORY SECTION ---------------------------
    def _build_history_section(self):
        panel = make_panel_frame()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.addWidget(make_title_label("NOISE LEVEL HISTORY"))

        self.history_plot = pg.PlotWidget()
        self.history_plot.showGrid(x=False, y=True, alpha=0.2)
        self.history_plot.setLabel("left", "Estimated Noise Level")
        self.history_plot.setLabel("bottom", "Time")
        self.history_plot.addLegend(offset=(10, 5))
        self.history_raw_curve = self.history_plot.plot(
            pen=pg.mkPen(COLOR_RED, width=2), name="Raw Noise"
        )
        self.history_processed_curve = self.history_plot.plot(
            pen=pg.mkPen(COLOR_GREEN, width=2), name="Processed Noise"
        )
        self.history_plot.setFixedHeight(170)
        layout.addWidget(self.history_plot)

        return panel

    # ------------------------- PIPELINE SECTION ---------------------------
    def _build_pipeline_section(self):
        panel = make_panel_frame()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.addWidget(make_title_label("PROCESSING PIPELINE"))

        row = QHBoxLayout()
        row.setSpacing(6)
        self.pipeline_labels = {}
        stages = [
            ("AUDIO INPUT", "input"),
            ("SIGNAL ANALYSIS", "analysis"),
            ("ADAPTIVE FILTERING", "filtering"),
            ("COMMUNICATION OUTPUT", "output"),
        ]
        for index, (text, key) in enumerate(stages):
            stage_label = QLabel(text)
            stage_label.setAlignment(Qt.AlignCenter)
            stage_label.setFixedHeight(34)
            stage_font = QFont()
            stage_font.setPointSize(9)
            stage_font.setBold(True)
            stage_label.setFont(stage_font)
            self._set_pipeline_stage_style(stage_label, active=False)
            self.pipeline_labels[key] = stage_label
            row.addWidget(stage_label, stretch=1)
            if index < len(stages) - 1:
                arrow = QLabel("\u2192")
                arrow.setAlignment(Qt.AlignCenter)
                arrow.setStyleSheet(f"color: {COLOR_SUBTEXT}; border: none;")
                row.addWidget(arrow)

        layout.addLayout(row)
        return panel

    def _set_pipeline_stage_style(self, label, active):
        if active:
            label.setStyleSheet(
                f"background-color: {COLOR_BLUE}; color: #ffffff; "
                f"border-radius: 3px; border: none;"
            )
        else:
            label.setStyleSheet(
                f"background-color: #f0f1f3; color: {COLOR_TEXT}; "
                f"border-radius: 3px; border: 1px solid {COLOR_BORDER};"
            )

    # ------------------------- TIMELINE SECTION ---------------------------
    def _build_timeline_section(self):
        panel = make_panel_frame()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.addWidget(make_title_label("SYSTEM EVENT TIMELINE"))

        self.timeline_table = QTableWidget(0, 2)
        self.timeline_table.setHorizontalHeaderLabels(["TIME", "EVENT"])
        self.timeline_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.timeline_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.timeline_table.verticalHeader().setVisible(False)
        self.timeline_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.timeline_table.setSelectionMode(QTableWidget.NoSelection)
        self.timeline_table.setShowGrid(False)
        self.timeline_table.setStyleSheet(
            f"QTableWidget {{ border: none; color: {COLOR_TEXT}; }}"
            f"QHeaderView::section {{ background-color: #f0f1f3; border: none; "
            f"padding: 4px; color: {COLOR_SUBTEXT}; font-weight: bold; }}"
        )
        layout.addWidget(self.timeline_table)

        return panel

    # ------------------------- CONTROL PANEL ---------------------------
    def _build_control_panel(self):
        panel = make_panel_frame()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)

        self.start_button = QPushButton("START MONITORING")
        self.stop_button = QPushButton("STOP MONITORING")
        self.reset_button = QPushButton("RESET")

        for button, color in (
            (self.start_button, COLOR_GREEN),
            (self.stop_button, COLOR_ORANGE),
            (self.reset_button, COLOR_SUBTEXT),
        ):
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                f"""
                QPushButton {{
                    background-color: {color};
                    color: #ffffff;
                    padding: 8px 16px;
                    border-radius: 3px;
                    font-weight: bold;
                    border: none;
                }}
                QPushButton:hover {{ opacity: 0.9; }}
                """
            )

        self.start_button.clicked.connect(self._on_start_monitoring)
        self.stop_button.clicked.connect(self._on_stop_monitoring)
        self.reset_button.clicked.connect(self._on_reset)

        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.reset_button)
        layout.addStretch(1)

        self.esp_status_label = make_subtext_label("ESP8266: --", size=9)
        layout.addWidget(self.esp_status_label)

        return panel

    # ------------------------------------------------------------------
    # BUTTON HANDLERS
    # ------------------------------------------------------------------
    def _on_start_monitoring(self):
        self.monitoring_active = True
        self._transition_state(STATE_MONITORING)
        self._add_event("Monitoring started")

    def _on_stop_monitoring(self):
        self.monitoring_active = False
        self._transition_state(STATE_PAUSED)
        self._add_event("Monitoring paused")

    def _on_reset(self):
        self.monitoring_active = False
        self.signal_engine = SignalEngine()
        self.noise_history_raw.clear()
        self.noise_history_processed.clear()
        self.history_x.clear()
        self._history_counter = 0
        self.raw_curve.setData([], [])
        self.filtered_curve.setData([], [])
        self.history_raw_curve.setData([], [])
        self.history_processed_curve.setData([], [])
        self.timeline_table.setRowCount(0)
        self.noise_level_value_label.setText("-- dB")
        self.noise_reduction_value_label.setText("-- %")
        self.quality_before_label.setText("--")
        self.quality_after_label.setText("--")
        self.snr_before_label.setText("Before Processing: -- dB")
        self.snr_after_label.setText("After Processing: -- dB")
        self.system_state = STATE_START
        self.ticks_in_state = 0
        self._update_pipeline_highlight()
        self.serial_manager.send_command(SERIAL_COMMANDS[STATE_START])
        self._add_event("System reset")

    # ------------------------------------------------------------------
    # LIVE UPDATE LOOP
    # ------------------------------------------------------------------
    def _on_timer_tick(self):
        self._update_esp_status_label()

        if not self.monitoring_active:
            self.ticks_in_state += 1
            return

        raw_signal, processed_signal, voice_reference = self.signal_engine.generate_window()
        metrics = self.signal_engine.compute_metrics(raw_signal, processed_signal, voice_reference)
        self.last_metrics = metrics

        x_axis = np.arange(len(raw_signal))
        self.raw_curve.setData(x_axis, raw_signal)
        self.filtered_curve.setData(x_axis, processed_signal)

        self._update_metric_panels(metrics)
        self._update_noise_history(metrics)
        self._update_state_machine(metrics)

        self.ticks_in_state += 1

    def _update_metric_panels(self, metrics):
        noise_db = metrics["noise_db_before"]
        self.noise_level_value_label.setText(f"{noise_db:.0f} dB")
        self.noise_level_bar.setValue(int(min(100, max(0, (noise_db - 38) / 52 * 100))))

        reduction = metrics["noise_reduction_pct"]
        self.noise_reduction_value_label.setText(f"{reduction:.0f} %")
        self.noise_reduction_bar.setValue(int(min(100, max(0, reduction))))

        snr_before = metrics["snr_before"]
        snr_after = metrics["snr_after"]
        self.snr_before_label.setText(f"Before Processing: {snr_before:.1f} dB")
        self.snr_after_label.setText(f"After Processing: {snr_after:.1f} dB")

        quality_before = "ACCEPTABLE" if snr_before >= 6 else "DEGRADED"
        quality_after = "IMPROVED" if snr_after >= snr_before + 2 else "ACCEPTABLE"
        self.quality_before_label.setText(quality_before)
        self.quality_before_label.setStyleSheet(
            f"color: {COLOR_ORANGE if quality_before == 'DEGRADED' else COLOR_GREEN}; border: none;"
        )
        self.quality_after_label.setText(quality_after)
        self.quality_after_label.setStyleSheet(f"color: {COLOR_GREEN}; border: none;")

    def _update_noise_history(self, metrics):
        self._history_counter += 1
        self.history_x.append(self._history_counter)
        self.noise_history_raw.append(metrics["noise_db_before"])
        self.noise_history_processed.append(metrics["noise_db_after"])

        x_vals = list(self.history_x)
        self.history_raw_curve.setData(x_vals, list(self.noise_history_raw))
        self.history_processed_curve.setData(x_vals, list(self.noise_history_processed))

    # ------------------------------------------------------------------
    # STATE MACHINE
    # ------------------------------------------------------------------
    def _update_state_machine(self, metrics):
        if self.ticks_in_state < MIN_STATE_HOLD_TICKS:
            return

        noise_db = metrics["noise_db_before"]

        if self.system_state == STATE_MONITORING:
            if noise_db > 72:
                self._transition_state(STATE_HIGH_NOISE)
                self._add_event("Elevated noise detected")
        elif self.system_state == STATE_HIGH_NOISE:
            self._transition_state(STATE_PROCESSING)
            self._add_event("Adaptive filtering activated")
        elif self.system_state == STATE_PROCESSING:
            self._transition_state(STATE_IMPROVED)
            self._add_event("Signal quality improved")
        elif self.system_state == STATE_IMPROVED:
            self._transition_state(STATE_MONITORING)
            self._add_event("Monitoring resumed")
        elif self.system_state in (STATE_START, STATE_PAUSED):
            self._transition_state(STATE_MONITORING)

    def _transition_state(self, new_state):
        self.system_state = new_state
        self.ticks_in_state = 0
        self._update_pipeline_highlight()
        self.serial_manager.send_command(SERIAL_COMMANDS[new_state])

    def _update_pipeline_highlight(self):
        active_key = {
            STATE_START: "input",
            STATE_MONITORING: "analysis",
            STATE_HIGH_NOISE: "analysis",
            STATE_PROCESSING: "filtering",
            STATE_IMPROVED: "output",
            STATE_PAUSED: "input",
        }.get(self.system_state, "input")

        for key, label in self.pipeline_labels.items():
            self._set_pipeline_stage_style(label, active=(key == active_key))

    # ------------------------------------------------------------------
    # EVENT TIMELINE
    # ------------------------------------------------------------------
    def _add_event(self, description):
        timestamp = datetime.now().strftime("%H:%M:%S")
        row = 0
        self.timeline_table.insertRow(row)
        time_item = QTableWidgetItem(timestamp)
        event_item = QTableWidgetItem(description)
        time_item.setForeground(QColor(COLOR_SUBTEXT))
        event_item.setForeground(QColor(COLOR_TEXT))
        self.timeline_table.setItem(row, 0, time_item)
        self.timeline_table.setItem(row, 1, event_item)

        while self.timeline_table.rowCount() > MAX_TIMELINE_EVENTS:
            self.timeline_table.removeRow(self.timeline_table.rowCount() - 1)

    # ------------------------------------------------------------------
    # ESP8266 STATUS
    # ------------------------------------------------------------------
    def _update_esp_status_label(self):
        if self.serial_manager.connected:
            self.esp_status_label.setText("ESP8266: CONNECTED")
            self.esp_status_label.setStyleSheet(f"color: {COLOR_GREEN}; border: none;")
        else:
            self.esp_status_label.setText("ESP8266: DISCONNECTED")
            self.esp_status_label.setStyleSheet(f"color: {COLOR_SUBTEXT}; border: none;")

    # ------------------------------------------------------------------
    # SHUTDOWN
    # ------------------------------------------------------------------
    def closeEvent(self, event):
        try:
            self.timer.stop()
        except Exception:
            pass
        try:
            self.serial_manager.close()
        except Exception:
            pass
        event.accept()


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    app = QApplication(sys.argv)
    window = SentinelVoiceDashboard()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

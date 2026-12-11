import os
import sys
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                               QPushButton, QLabel, QFileDialog, QProgressBar, 
                               QTextEdit, QDoubleSpinBox, QCheckBox, QRadioButton,
                               QButtonGroup, QGroupBox, QFormLayout)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap

from utils.config import app_config
from processing.pipeline import VideoPipeline

class ProcessingWorker(QThread):
    progress_signal = Signal(int)
    log_signal = Signal(str)
    preview_signal = Signal(np.ndarray)
    finished_signal = Signal(bool)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.pipeline = VideoPipeline(
            config,
            progress_callback=self.progress_signal.emit,
            log_callback=self.log_signal.emit,
            frame_callback=self.preview_signal.emit
        )

    def run(self):
        try:
            success = self.pipeline.run()
            self.finished_signal.emit(success)
        except Exception as e:
            self.log_signal.emit(f"Error during processing: {e}")
            self.finished_signal.emit(False)

    def cancel(self):
        if self.pipeline:
            self.pipeline.cancel()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VideoProcessor Time-Lapse Generator")
        self.resize(900, 700)
        self.worker = None

        self.init_ui()
        self.apply_dark_theme()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Settings Group
        settings_group = QGroupBox("Configuration")
        settings_layout = QFormLayout()

        # Input / Output
        self.lbl_input = QLabel(app_config.get("input_dir") or "Not selected")
        btn_input = QPushButton("Select Input Folder")
        btn_input.clicked.connect(self.select_input)
        
        self.lbl_music = QLabel(app_config.get("music_path") or "Not selected")
        btn_music = QPushButton("Select Background Music")
        btn_music.clicked.connect(self.select_music)

        settings_layout.addRow(btn_input, self.lbl_input)
        settings_layout.addRow(btn_music, self.lbl_music)

        # Multipliers
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(1.0, 32.0)
        self.spin_speed.setValue(app_config.get("speed_multiplier", 4.0))
        settings_layout.addRow("Speed Multiplier:", self.spin_speed)

        # Blurring Options (3 radio buttons)
        blur_layout = QHBoxLayout()
        self.radio_no_blur = QRadioButton("Don't blur")
        self.radio_blur_vehicle = QRadioButton("Blur vehicle")
        self.radio_blur_plate = QRadioButton("Blur number plate")

        self.radio_no_blur.setToolTip("Don't blur (don't load these models)")
        self.radio_blur_vehicle.setToolTip("Blur vehicle")
        self.radio_blur_plate.setToolTip("Blur number plate")

        self.blur_group = QButtonGroup(self)
        self.blur_group.addButton(self.radio_no_blur, 1)
        self.blur_group.addButton(self.radio_blur_vehicle, 2)
        self.blur_group.addButton(self.radio_blur_plate, 3)

        current_blur_mode = app_config.get("blur_mode", 1)
        if current_blur_mode is None:
            current_blur_mode = 3 if app_config.get("blur_plates", False) else 1

        mode_str = str(current_blur_mode).lower().strip()
        if mode_str in ("2", "vehicle"):
            self.radio_blur_vehicle.setChecked(True)
        elif mode_str in ("3", "plate"):
            self.radio_blur_plate.setChecked(True)
        else:
            self.radio_no_blur.setChecked(True)

        blur_layout.addWidget(self.radio_no_blur)
        blur_layout.addWidget(self.radio_blur_vehicle)
        blur_layout.addWidget(self.radio_blur_plate)
        blur_layout.addStretch()
        settings_layout.addRow("Blurring:", blur_layout)

        # Preview Checkbox
        preview_layout = QHBoxLayout()
        self.chk_face_blur = QCheckBox("Blur Human Face")
        self.chk_face_blur.setChecked(app_config.get("blur_human_face", False))
        self.chk_preview = QCheckBox("Enable Video Preview")
        self.chk_preview.setChecked(app_config.get("enable_video_preview", False))
        preview_layout.addWidget(self.chk_face_blur)
        preview_layout.addWidget(self.chk_preview)
        preview_layout.addStretch()
        settings_layout.addRow("", preview_layout)

        settings_group.setLayout(settings_layout)
        main_layout.addWidget(settings_group)

        # Video Preview
        self.lbl_preview = QLabel("Video Preview")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setMinimumHeight(360)
        self.lbl_preview.setStyleSheet("background-color: #000; color: #fff;")
        main_layout.addWidget(self.lbl_preview)

        # Logs
        self.txt_logs = QTextEdit()
        self.txt_logs.setReadOnly(True)
        main_layout.addWidget(self.txt_logs)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)

        # Controls
        controls_layout = QHBoxLayout()
        self.btn_start = QPushButton("Start Processing")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)

        self.btn_start.clicked.connect(self.start_processing)
        self.btn_cancel.clicked.connect(self.cancel_processing)

        controls_layout.addWidget(self.btn_start)
        controls_layout.addWidget(self.btn_cancel)
        main_layout.addLayout(controls_layout)

    def get_blur_mode(self):
        if self.radio_blur_vehicle.isChecked():
            return 2
        elif self.radio_blur_plate.isChecked():
            return 3
        return 1

    def set_blur_mode(self, mode):
        mode_str = str(mode).lower().strip()
        if mode_str in ("2", "vehicle"):
            self.radio_blur_vehicle.setChecked(True)
        elif mode_str in ("3", "plate"):
            self.radio_blur_plate.setChecked(True)
        else:
            self.radio_no_blur.setChecked(True)

    def get_blur_human_face(self):
        return self.chk_face_blur.isChecked()

    def set_blur_human_face(self, val):
        self.chk_face_blur.setChecked(bool(val))

    @property
    def chk_blur(self):
        class _ChkBlurAdapter:
            def __init__(self, main_win):
                self._win = main_win
            def isChecked(self):
                return self._win.radio_blur_plate.isChecked()
            def setChecked(self, val):
                if val:
                    self._win.radio_blur_plate.setChecked(True)
                else:
                    self._win.radio_no_blur.setChecked(True)
        return _ChkBlurAdapter(self)

    def select_input(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Input Folder")
        if folder:
            self.lbl_input.setText(folder)
            app_config.set("input_dir", folder)

    def select_music(self):
        file, _ = QFileDialog.getOpenFileName(
            self,
            "Select Music File",
            "",
            "Audio Files (*.mp3 *.wav *.aac *.m4a *.flac);;All Files (*)"
        )
        if file:
            self.lbl_music.setText(file)
            app_config.set("music_path", file)

    def start_processing(self):
        if not app_config.get("input_dir"):
            self.append_log("Error: Please select an input directory.")
            return

        # Clean up any existing worker thread before launching a new one
        if self.worker is not None:
            try:
                if hasattr(self.worker, "isRunning") and self.worker.isRunning():
                    self.worker.cancel()
                    self.worker.wait(3000)
            except Exception:
                pass
            self.worker = None

        # Update config from UI
        blur_mode = self.get_blur_mode()
        app_config.set("speed_multiplier", self.spin_speed.value())
        app_config.set("blur_mode", blur_mode)
        app_config.set("blur_human_face", self.chk_face_blur.isChecked())
        app_config.set("enable_video_preview", self.chk_preview.isChecked())

        if not self.chk_preview.isChecked():
            self.lbl_preview.clear()
            self.lbl_preview.setText("Video Preview")

        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.txt_logs.clear()
        self.progress_bar.setValue(0)

        self.worker = ProcessingWorker(app_config, parent=self)
        self.worker.progress_signal.connect(self.progress_bar.setValue)
        self.worker.log_signal.connect(self.append_log)
        self.worker.preview_signal.connect(self.update_preview)
        self.worker.finished_signal.connect(self.processing_finished)
        self.worker.start()

    def cancel_processing(self):
        if self.worker:
            self.append_log("Cancelling... Please wait.")
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)

    def processing_finished(self, success):
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)

        # Wait for worker thread to completely exit run() before clearing reference
        if self.worker is not None:
            try:
                if hasattr(self.worker, "wait"):
                    self.worker.wait(5000)
            except Exception:
                pass
            self.worker = None

        if success:
            self.append_log("Workflow finished successfully.")
            self.progress_bar.setValue(100)
        else:
            self.append_log("Workflow failed or was cancelled.")

    def closeEvent(self, event):
        if self.worker is not None:
            try:
                if hasattr(self.worker, "isRunning") and self.worker.isRunning():
                    self.worker.cancel()
                    if not self.worker.wait(3000):
                        self.worker.terminate()
                        self.worker.wait(1000)
            except Exception:
                pass
            self.worker = None
        event.accept()

    def append_log(self, text):
        self.txt_logs.append(text)

    def update_preview(self, frame_array):
        if not self.chk_preview.isChecked():
            return
        h, w, ch = frame_array.shape
        bytes_per_line = ch * w
        q_img = QImage(frame_array.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        # Scaled to fit label
        self.lbl_preview.setPixmap(pixmap.scaled(self.lbl_preview.width(), self.lbl_preview.height(), Qt.KeepAspectRatio))

    def apply_dark_theme(self):
        # Basic Dark Mode
        assets_dir = Path(__file__).resolve().parent / "assets"
        up_arrow_path = (assets_dir / "up_arrow.svg").as_posix()
        down_arrow_path = (assets_dir / "down_arrow.svg").as_posix()
        checkmark_path = (assets_dir / "checkmark.svg").as_posix()

        style = """
            QWidget {
                background-color: #2b2b2b;
                color: #ffffff;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                font-size: 14px;
            }
            QPushButton {
                background-color: #0078D7;
                border-radius: 4px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #1084ea;
            }
            QPushButton:disabled {
                background-color: #555555;
            }
            QTextEdit, QSpinBox {
                background-color: #1e1e1e;
                border: 1px solid #333333;
            }
            QDoubleSpinBox {
                background-color: #1e1e1e;
                color: #ffffff;
                border: 1px solid #333333;
                border-radius: 4px;
                min-height: 36px;
                padding-right: 32px;
                font-size: 14px;
            }
            QDoubleSpinBox::up-button {
                subcontrol-origin: border;
                subcontrol-position: top right;
                width: 30px;
                background-color: #2e2e2e;
                border-left: 1px solid #333333;
                border-bottom: 1px solid #333333;
                border-top-right-radius: 4px;
            }
            QDoubleSpinBox::up-button:hover {
                background-color: #3e3e3e;
            }
            QDoubleSpinBox::up-button:pressed {
                background-color: #0078D7;
            }
            QDoubleSpinBox::up-arrow {
                image: url("__UP_ARROW_PATH__");
                width: 10px;
                height: 10px;
            }
            QDoubleSpinBox::down-button {
                subcontrol-origin: border;
                subcontrol-position: bottom right;
                width: 30px;
                background-color: #2e2e2e;
                border-left: 1px solid #333333;
                border-bottom-right-radius: 4px;
            }
            QDoubleSpinBox::down-button:hover {
                background-color: #3e3e3e;
            }
            QDoubleSpinBox::down-button:pressed {
                background-color: #0078D7;
            }
            QDoubleSpinBox::down-arrow {
                image: url("__DOWN_ARROW_PATH__");
                width: 10px;
                height: 10px;
            }
            QGroupBox {
                border: 1px solid #444444;
                margin-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px 0 3px;
            }
            QRadioButton {
                color: #ffffff;
                spacing: 8px;
            }
            QRadioButton::indicator {
                width: 16px;
                height: 16px;
                border-radius: 8px;          /* Half of width/height for a perfect circle */
                border: 1px solid #888888;   /* 1px border instead of 2px */
                background-color: #1e1e1e;
            }
            QRadioButton::indicator:hover {
                border-color: #0078D7;
            }
            QRadioButton::indicator:checked {
                border: 1px solid #0078D7;   /* 1px border instead of 2px */
                background: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.5, fx: 0.5, fy: 0.5,
                    stop: 0.0 #ffffff,
                    stop: 0.45 #ffffff,
                    stop: 0.50 #1e1e1e,      /* Prevents bleeding by keeping the background dark */
                    stop: 1.0 #1e1e1e);
            }
            QRadioButton::indicator:disabled {
                border-color: #555555;
                background-color: #2b2b2b;
            }
            QCheckBox {
                color: #ffffff;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border-radius: 3px;
                border: 1px solid #888888;
                background-color: #1e1e1e;
            }
            QCheckBox::indicator:hover {
                border-color: #0078D7;
            }
            QCheckBox::indicator:checked {
                border: 1px solid #0078D7;
                background-color: #0078D7;
                image: url("__CHECKMARK_PATH__");
            }
            QCheckBox::indicator:disabled {
                border-color: #555555;
                background-color: #2b2b2b;
            }
        """.replace("__UP_ARROW_PATH__", up_arrow_path).replace("__DOWN_ARROW_PATH__", down_arrow_path).replace("__CHECKMARK_PATH__", checkmark_path)

        self.setStyleSheet(style)


import os
import signal
import sys
import threading
import time
from pathlib import Path
from utils.logger import logger
from processing.pipeline import VideoPipeline

class ServiceRunner:
    """
    Headless service runner for VideoProcessor.
    Supports single-batch run (run-once) or continuous polling loops,
    with safe cancellation and OS signal handling (SIGINT / SIGTERM).
    """

    def __init__(self, config=None, interval_seconds=None):
        from utils.config import app_config
        self.config = config if config is not None else app_config

        if interval_seconds is not None:
            self.interval_seconds = max(0, int(interval_seconds))
        else:
            self.interval_seconds = max(0, int(self.config.get("service_interval_seconds", 0) or 0))

        self.stop_event = threading.Event()
        self.current_pipeline = None
        self._register_signals()

    def _register_signals(self):
        try:
            signal.signal(signal.SIGINT, self._handle_signal)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, self._handle_signal)
            if hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, self._handle_signal)
        except (ValueError, AttributeError):
            # Raised if not running in the main thread or environment does not support signals
            pass

    def _handle_signal(self, signum, frame):
        logger.info(f"Received stop signal ({signum}). Requesting service shutdown...")
        self.stop()

    def stop(self):
        """Signals the service loop and any active processing pipeline to stop."""
        self.stop_event.set()
        if self.current_pipeline:
            logger.info("Cancelling active video pipeline...")
            self.current_pipeline.cancel()

    def _create_service_config(self):
        """Returns a configuration dictionary guaranteed to disable UI video preview."""
        if hasattr(self.config, "settings"):
            cfg = dict(self.config.settings)
        elif isinstance(self.config, dict):
            cfg = dict(self.config)
        else:
            cfg = {}
        # Video preview must always be disabled in headless service mode
        cfg["enable_video_preview"] = False
        return cfg

    def run_cycle(self) -> bool:
        """
        Executes a single pipeline run on the configured input directory.
        Returns True if processing succeeded, False otherwise.
        """
        input_dir_str = self.config.get("input_dir", "")
        if not input_dir_str:
            logger.warning("Service: No input_dir specified in configuration.")
            return False

        input_dir = Path(input_dir_str)
        if not input_dir.exists():
            logger.warning(f"Service: Input directory '{input_dir}' does not exist.")
            return False

        logger.info(f"Service: Starting processing cycle for directory '{input_dir}'...")
        service_cfg = self._create_service_config()
        pipeline = VideoPipeline(service_cfg)
        self.current_pipeline = pipeline

        try:
            success = pipeline.run()
            if success:
                logger.info("Service: Processing cycle completed successfully.")
            else:
                logger.warning("Service: Processing cycle ended without completing (no files, error, or cancelled).")
            return success
        except Exception as e:
            logger.error(f"Service: Unexpected error during processing cycle: {e}", exc_info=True)
            return False
        finally:
            self.current_pipeline = None

    def run(self) -> int:
        """
        Runs the service.
        If interval_seconds <= 0, runs once and returns exit code (0 on success, 1 on failure).
        If interval_seconds > 0, enters a continuous monitoring loop and returns 0 when stopped.
        """
        logger.info(
            f"VideoProcessor Service started (interval: {self.interval_seconds}s, "
            f"input_dir: '{self.config.get('input_dir')}', "
            f"output_dir: '{self.config.get('output_dir')}')."
        )

        if self.interval_seconds <= 0:
            # One-shot batch execution
            success = self.run_cycle()
            return 0 if success else 1

        # Continuous / periodic loop execution
        logger.info(
            f"Service continuous loop active. Polling every {self.interval_seconds}s. "
            f"Press Ctrl+C to terminate."
        )
        while not self.stop_event.is_set():
            self.run_cycle()
            if self.stop_event.is_set():
                break
            # Wait for interval or stop signal
            self.stop_event.wait(timeout=self.interval_seconds)

        logger.info("Service has shut down cleanly.")
        return 0

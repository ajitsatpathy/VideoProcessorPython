import argparse
import os
import sys

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="VideoProcessor Time-Lapse Generator - Dual Mode (GUI / Service)"
    )
    parser.add_argument(
        "--mode",
        choices=["gui", "service"],
        default=None,
        help="Execution mode ('gui' or 'service'). Overrides config.json."
    )
    parser.add_argument(
        "--gui",
        dest="mode",
        action="store_const",
        const="gui",
        help="Run in GUI mode (overrides config.json)."
    )
    parser.add_argument(
        "--service",
        dest="mode",
        action="store_const",
        const="service",
        help="Run as a headless background service (overrides config.json)."
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Service loop polling interval in seconds (0 for run-once batch)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom configuration JSON file."
    )
    return parser.parse_known_args(argv)


def run_gui(remaining_args=None):
    from PySide6.QtWidgets import QApplication
    from gui.main_window import MainWindow

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

    qt_args = [sys.argv[0]] + (remaining_args or [])
    app = QApplication(qt_args)
    app.setApplicationName("VideoProcessor")
    app.setOrganizationName("VideoProcessor")
    window = MainWindow()
    window.show()
    return app.exec()


def run_service(cfg, interval=None):
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    from processing.service_runner import ServiceRunner
    runner = ServiceRunner(config=cfg, interval_seconds=interval)
    return runner.run()


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    args, remaining = parse_args(argv)

    if args.config:
        from utils.config import Config
        cfg = Config(config_path=args.config)
    else:
        from utils.config import app_config as cfg

    # Resolution precedence: CLI flag > config.json > default ('gui')
    mode = args.mode or cfg.get("mode", "gui")
    mode_str = str(mode).strip().lower()

    if mode_str == "service":
        exit_code = run_service(cfg, interval=args.interval)
        if argv is not None:
            return exit_code
        sys.exit(exit_code)
    else:
        exit_code = run_gui(remaining)
        if argv is not None:
            return exit_code
        sys.exit(exit_code)


if __name__ == "__main__":
    main()

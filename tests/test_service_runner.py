import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from processing.service_runner import ServiceRunner
from main import parse_args, main


class TestServiceRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.temp_dir.name) / "input"
        self.output_dir = Path(self.temp_dir.name) / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()

        self.mock_config = {
            "mode": "service",
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "enable_video_preview": True,
            "service_interval_seconds": 0
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_init_sets_interval_and_disables_preview(self):
        runner = ServiceRunner(config=self.mock_config, interval_seconds=15)
        self.assertEqual(runner.interval_seconds, 15)

        cfg = runner._create_service_config()
        self.assertFalse(cfg["enable_video_preview"])

    def test_run_cycle_returns_false_when_input_dir_missing(self):
        runner = ServiceRunner(config={"input_dir": ""})
        self.assertFalse(runner.run_cycle())

    def test_run_cycle_returns_false_when_input_dir_not_exists(self):
        runner = ServiceRunner(config={"input_dir": str(Path(self.temp_dir.name) / "nonexistent")})
        self.assertFalse(runner.run_cycle())

    @patch("processing.service_runner.VideoPipeline")
    def test_run_cycle_success(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = True
        mock_pipeline_cls.return_value = mock_pipeline

        runner = ServiceRunner(config=self.mock_config)
        success = runner.run_cycle()

        self.assertTrue(success)
        mock_pipeline.run.assert_called_once()
        self.assertIsNone(runner.current_pipeline)

    @patch("processing.service_runner.VideoPipeline")
    def test_run_cycle_handles_exception_gracefully(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.run.side_effect = RuntimeError("Processing error")
        mock_pipeline_cls.return_value = mock_pipeline

        runner = ServiceRunner(config=self.mock_config)
        success = runner.run_cycle()

        self.assertFalse(success)
        self.assertIsNone(runner.current_pipeline)

    @patch("processing.service_runner.VideoPipeline")
    def test_stop_cancels_active_pipeline(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline_cls.return_value = mock_pipeline

        runner = ServiceRunner(config=self.mock_config)
        runner.current_pipeline = mock_pipeline
        runner.stop()

        self.assertTrue(runner.stop_event.is_set())
        mock_pipeline.cancel.assert_called_once()

    @patch.object(ServiceRunner, "run_cycle", return_value=True)
    def test_run_batch_mode_success(self, mock_run_cycle):
        runner = ServiceRunner(config=self.mock_config, interval_seconds=0)
        exit_code = runner.run()

        self.assertEqual(exit_code, 0)
        mock_run_cycle.assert_called_once()

    @patch.object(ServiceRunner, "run_cycle", return_value=False)
    def test_run_batch_mode_failure(self, mock_run_cycle):
        runner = ServiceRunner(config=self.mock_config, interval_seconds=0)
        exit_code = runner.run()

        self.assertEqual(exit_code, 1)
        mock_run_cycle.assert_called_once()

    @patch.object(ServiceRunner, "run_cycle")
    def test_run_continuous_loop_stops_on_event(self, mock_run_cycle):
        runner = ServiceRunner(config=self.mock_config, interval_seconds=10)

        # Stop after the first iteration
        def side_effect():
            runner.stop_event.set()
            return True

        mock_run_cycle.side_effect = side_effect

        exit_code = runner.run()
        self.assertEqual(exit_code, 0)
        self.assertEqual(mock_run_cycle.call_count, 1)


class TestMainCLIAndRouting(unittest.TestCase):
    def test_parse_args_defaults(self):
        args, remaining = parse_args([])
        self.assertIsNone(args.mode)
        self.assertIsNone(args.interval)
        self.assertIsNone(args.config)

    def test_parse_args_service_flag(self):
        args, _ = parse_args(["--service", "--interval", "10"])
        self.assertEqual(args.mode, "service")
        self.assertEqual(args.interval, 10)

    def test_parse_args_gui_flag(self):
        args, _ = parse_args(["--gui"])
        self.assertEqual(args.mode, "gui")

    def test_parse_args_explicit_mode(self):
        args, _ = parse_args(["--mode", "service"])
        self.assertEqual(args.mode, "service")

    @patch("main.run_service", return_value=0)
    def test_main_runs_service_when_mode_is_service(self, mock_run_service):
        exit_code = main(["--service"])
        self.assertEqual(exit_code, 0)
        mock_run_service.assert_called_once()

    @patch("main.run_gui", return_value=0)
    def test_main_runs_gui_when_mode_is_gui(self, mock_run_gui):
        exit_code = main(["--gui"])
        self.assertEqual(exit_code, 0)
        mock_run_gui.assert_called_once()

    @patch("main.run_service", return_value=0)
    @patch("utils.config.app_config.get", return_value="service")
    def test_main_runs_service_from_config(self, mock_cfg_get, mock_run_service):
        exit_code = main([])
        self.assertEqual(exit_code, 0)
        mock_run_service.assert_called_once()


if __name__ == "__main__":
    unittest.main()

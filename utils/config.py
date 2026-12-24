import json
import os
from pathlib import Path

class Config:
    def __init__(self, config_path="config.json"):
        self.config_path = Path(config_path)
        self.settings = {
            "mode": "gui",
            "service_interval_seconds": 0,
            "input_dir": "",
            "output_dir": "output",
            "output_filename": "Timelapse_output",
            "speed_multiplier": 4.0,
            "music_path": "",
            "music_volume": 0.5,
            "min_stationary_seconds": 3.0,
            "motion_threshold": 150000,
            "blur_mode": 1,
            "blur_human_face": False,
            "enable_gpu": True,
            "enable_video_preview": False
        }
        self.load()

    @staticmethod
    def _normalize_mode(value):
        if not value:
            return "gui"
        val = str(value).strip().lower()
        if val in ("service", "headless", "daemon", "cli", "background"):
            return "service"
        return "gui"

    @staticmethod
    def _normalize_bool(value, default=False):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "on")
        try:
            return bool(int(value))
        except (ValueError, TypeError):
            return bool(value)

    @staticmethod
    def _normalize_blur_mode(value):
        if value is None:
            return 1
        val_str = str(value).lower().strip()
        if val_str in ("2", "vehicle"):
            return 2
        elif val_str in ("3", "plate"):
            return 3
        elif val_str in ("1", "none"):
            return 1
        try:
            val_int = int(value)
            if val_int in (1, 2, 3):
                return val_int
        except (ValueError, TypeError):
            pass
        return 1

    def load(self):
        if self.config_path.exists():
            try:
                with open(self.config_path, "r") as f:
                    loaded = json.load(f)
                    self.settings.update(loaded)
                    mode_val = loaded.get("mode", loaded.get("execution_mode"))
                    if mode_val is not None:
                        self.settings["mode"] = self._normalize_mode(mode_val)
                    if "service_interval_seconds" in loaded:
                        try:
                            self.settings["service_interval_seconds"] = max(0, int(loaded["service_interval_seconds"]))
                        except (ValueError, TypeError):
                            self.settings["service_interval_seconds"] = 0
                    if "blur_mode" in loaded:
                        self.settings["blur_mode"] = self._normalize_blur_mode(loaded["blur_mode"])
                    elif "blur_plates" in loaded:
                        self.settings["blur_mode"] = 3 if loaded["blur_plates"] else 1
                    self.settings.pop("blur_plates", None)
                    if "blur_human_face" in loaded:
                        self.settings["blur_human_face"] = self._normalize_bool(loaded["blur_human_face"], False)
            except Exception as e:
                print(f"Error loading config: {e}")

    def save(self):
        try:
            self.settings.pop("blur_plates", None)
            with open(self.config_path, "w") as f:
                json.dump(self.settings, f, indent=4)
        except Exception as e:
            print(f"Error saving config: {e}")

    def get(self, key, default=None):
        if key == "blur_plates":
            mode = self.settings.get("blur_mode", 1)
            return mode in (3, "3", "plate")
        if key == "execution_mode":
            return self.settings.get("mode", "gui")
        return self.settings.get(key, default)

    def set(self, key, value, auto_save=False):
        if key in ("mode", "execution_mode"):
            self.settings["mode"] = self._normalize_mode(value)
            if auto_save:
                self.save()
            return
        if key == "service_interval_seconds":
            try:
                self.settings["service_interval_seconds"] = max(0, int(value))
            except (ValueError, TypeError):
                self.settings["service_interval_seconds"] = 0
            if auto_save:
                self.save()
            return
        if key == "blur_plates":
            self.settings["blur_mode"] = 3 if value else 1
            if auto_save:
                self.save()
            return
        if key == "blur_mode":
            value = self._normalize_blur_mode(value)
        elif key == "blur_human_face":
            value = self._normalize_bool(value, False)
        self.settings[key] = value
        if auto_save:
            self.save()

    def __contains__(self, key):
        if key in ("blur_plates", "execution_mode"):
            return True
        return key in self.settings

    def __getitem__(self, key):
        if key not in self:
            raise KeyError(key)
        return self.get(key)

    def __setitem__(self, key, value):
        self.set(key, value)

    def __iter__(self):
        return iter(self.settings)

    def __len__(self):
        return len(self.settings)

    def keys(self):
        return self.settings.keys()

    def values(self):
        return self.settings.values()

    def items(self):
        return self.settings.items()

app_config = Config()

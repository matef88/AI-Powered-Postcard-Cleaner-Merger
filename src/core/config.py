"""
Configuration management for Postcard Cleaner.

Supports:
- YAML configuration files
- Local overrides (config.local.yaml)
- Environment variable overrides
- Programmatic access via dot notation
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from loguru import logger

from src.core.exceptions import ConfigurationError


class Config:
    """Configuration manager with hierarchical settings."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration from YAML file.

        Args:
            config_path: Path to main configuration file
        """
        self._config: Dict[str, Any] = {}
        self._config_path = Path(config_path)

        self._load_config()

    def _load_config(self) -> None:
        """Load configuration from files."""
        # Load main config
        if not self._config_path.exists():
            raise ConfigurationError(f"Configuration file not found: {self._config_path}")

        with open(self._config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}

        logger.debug(f"Loaded main config from {self._config_path}")

        # Load local overrides if exists
        local_config_path = self._config_path.parent / "config.local.yaml"
        if local_config_path.exists():
            with open(local_config_path, "r", encoding="utf-8") as f:
                local_config = yaml.safe_load(f) or {}
            self._merge_config(self._config, local_config)
            logger.debug(f"Loaded local overrides from {local_config_path}")

        # Apply environment variable overrides
        self._apply_env_overrides()

    def _merge_config(self, base: Dict, override: Dict) -> None:
        """Recursively merge override into base config."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides."""
        prefix = "POSTCARD_CLEANER_"

        for key, value in os.environ.items():
            if key.startswith(prefix):
                # Convert POSTCARD_CLEANER_GPU_DEVICE_ID to gpu.device_id
                config_key = key[len(prefix):].lower().replace("_", ".")

                # Try to convert to appropriate type
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                elif value.isdigit():
                    value = int(value)
                elif value.replace(".", "", 1).isdigit():
                    value = float(value)

                self.set(config_key, value)
                logger.debug(f"Applied env override: {config_key}={value}")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.

        Args:
            key: Configuration key (e.g., "gpu.device_id")
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation.

        Args:
            key: Configuration key (e.g., "gpu.device_id")
            value: Value to set
        """
        keys = key.split(".")
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section.

        Args:
            section: Section name (e.g., "gpu")

        Returns:
            Configuration section as dictionary
        """
        return self.get(section, {})

    def to_dict(self) -> Dict[str, Any]:
        """Return full configuration as dictionary."""
        return self._config.copy()

    def reload(self) -> None:
        """Reload configuration from files."""
        self._config = {}
        self._load_config()
        logger.info("Configuration reloaded")

    def validate(self) -> bool:
        """
        Validate configuration.

        Returns:
            True if valid, raises ConfigurationError otherwise
        """
        required_keys = [
            "app.name",
            "paths.models_dir",
            "detection.model_path",
            "ocr.detector_model",
            "ocr.recognizer_model",
        ]

        for key in required_keys:
            if self.get(key) is None:
                raise ConfigurationError(f"Missing required configuration: {key}")

        # Validate paths
        models_dir = Path(self.get("paths.models_dir"))
        if not models_dir.exists():
                logger.warning(f"Models directory does not exist: {models_dir}")

        return True


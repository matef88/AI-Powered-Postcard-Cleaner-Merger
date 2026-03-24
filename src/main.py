"""
Postcard Number Cleaner - Main Entry Point

Usage:
    python -m src.main          # Launch GUI
    python -m src.main --help   # Show help
"""

import sys
import argparse
from pathlib import Path
from loguru import logger

from src.core.config import Config
from src.core.exceptions import PostcardCleanerError


def setup_logging(config: Config) -> None:
    """Configure logging based on config settings."""
    log_level = config.get("app.log_level", "INFO")

    # Remove default handler
    logger.remove()

    # Add console handler
    logger.add(
        sys.stderr,
        level=log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> | {message}",
    )

    # Add file handler
    log_dir = Path(config.get("paths.data_dir", "data")) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_dir / "postcard_cleaner.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} | {message}",
    )

    logger.info(f"Logging initialized at {log_level} level")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Postcard Number Cleaner - Remove handwritten numbers from postcards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run in CLI mode (batch processing)",
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Input folder for batch processing (requires --no-gui)",
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output folder for batch processing (requires --no-gui)",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )

    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download required models",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__import__('src').__version__}",
    )

    return parser.parse_args()


def run_gui(config: Config) -> int:
    """Launch the GUI application."""
    try:
        from PyQt6.QtWidgets import QApplication
        from src.gui.app import PostcardCleanerApp

        app = QApplication(sys.argv)
        app.setApplicationName(config.get("app.name", "Postcard Cleaner"))
        app.setApplicationVersion(config.get("app.version", "1.0.0"))

        window = PostcardCleanerApp(config)
        window.show()

        return app.exec()

    except ImportError as e:
        logger.error(f"Failed to import GUI components: {e}")
        logger.error("Make sure PyQt6 is installed: pip install PyQt6")
        return 1


def run_cli(config: Config, input_path: str, output_path: str) -> int:
    """Run batch processing in CLI mode."""
    from src.core.pipeline import Pipeline
    from pathlib import Path

    logger.info("Running in CLI batch mode")

    input_dir = Path(input_path)
    output_dir = Path(output_path)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        pipeline = Pipeline(config)
        
        # Find all images
        image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        image_paths = [
            str(p) for p in input_dir.iterdir()
            if p.suffix.lower() in image_extensions
        ]

        if not image_paths:
            logger.error(f"No images found in {input_dir}")
            return 1

        logger.info(f"Found {len(image_paths)} images to process")

        results = pipeline.process_scanner_images(image_paths, str(output_dir))

        success_count = sum(
            1 for pc in results.postcards
            if pc.output_path is not None
        )
        logger.info(f"Processed {success_count}/{len(results.postcards)} postcards successfully")

        return 0 if success_count == len(results.postcards) else 1

    except PostcardCleanerError as e:
        logger.error(f"Processing failed: {e}")
        return 1


def download_models(config: Config) -> int:
    """Download required models."""
    logger.info("Downloading models...")
    
    models_dir = Path(config.get("paths.models_dir", "models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Model URLs would be defined here
    # For now, just create placeholder
    logger.info("Model download not yet implemented")
    logger.info("Please manually download models to the models/ directory")
    
    return 0


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Load configuration
    try:
        config = Config(args.config)
        if args.debug:
            config.set("app.debug", True)
            config.set("app.log_level", "DEBUG")
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return 1

    # Setup logging
    setup_logging(config)

    logger.info(f"Postcard Number Cleaner v{config.get('app.version', '1.0.0')}")

    # Handle model download
    if args.download_models:
        return download_models(config)

    # Run in appropriate mode
    if args.no_gui:
        if not args.input or not args.output:
            logger.error("--input and --output are required in --no-gui mode")
            return 1
        return run_cli(config, args.input, args.output)
    else:
        return run_gui(config)


if __name__ == "__main__":
    sys.exit(main())

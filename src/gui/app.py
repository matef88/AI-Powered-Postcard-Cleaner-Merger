"""
Postcard Cleaner Application

Main application class for the PyQt6 GUI.
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QSplashScreen,
    QMessageBox,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap, QIcon

from src.core.config import Config
from src.core.exceptions import PostcardCleanerError
from src.gui.main_window import MainWindow


class PostcardCleanerApp:
    """
    Main application class.
    
    Manages application lifecycle, configuration, and main window.
    """
    
    def __init__(self, config: Config):
        """
        Initialize application.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.app: Optional[QApplication] = None
        self.window: Optional[MainWindow] = None
        self.splash: Optional[QSplashScreen] = None

    def initialize(self) -> bool:
        """
        Initialize Qt application.
        
        Returns:
            True if initialization successful
        """
        try:
            # Enable high DPI scaling
            QApplication.setHighDpiScaleFactorRoundingPolicy(
                Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
            )
            
            # Create application
            self.app = QApplication(sys.argv)
            
            # Set application properties
            self.app.setApplicationName(
                self.config.get("app.name", "Postcard Cleaner")
            )
            self.app.setApplicationVersion(
                self.config.get("app.version", "1.0.0")
            )
            self.app.setOrganizationName("PostcardCleaner")
            
            # Apply style
            self._apply_style()
            
            logger.info("Application initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize application: {e}")
            return False

    def _apply_style(self) -> None:
        """Apply application style."""
        if self.app is None:
            return
        
        # Fusion style for consistent look across platforms
        self.app.setStyle("Fusion")
        
        # Apply stylesheet
        stylesheet = """
            QMainWindow {
                background-color: #f5f5f5;
            }
            
            QToolBar {
                background-color: #ffffff;
                border-bottom: 1px solid #e0e0e0;
                spacing: 8px;
                padding: 4px;
            }
            
            QToolButton {
                background-color: transparent;
                border: none;
                border-radius: 4px;
                padding: 8px;
            }
            
            QToolButton:hover {
                background-color: #e3f2fd;
            }
            
            QToolButton:pressed {
                background-color: #bbdefb;
            }
            
            QPushButton {
                background-color: #2196f3;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
            }
            
            QPushButton:hover {
                background-color: #1976d2;
            }
            
            QPushButton:pressed {
                background-color: #1565c0;
            }
            
            QPushButton:disabled {
                background-color: #bdbdbd;
            }
            
            QProgressBar {
                border: none;
                border-radius: 4px;
                background-color: #e0e0e0;
                text-align: center;
            }
            
            QProgressBar::chunk {
                background-color: #4caf50;
                border-radius: 4px;
            }
            
            QStatusBar {
                background-color: #ffffff;
                border-top: 1px solid #e0e0e0;
            }
            
            QDockWidget {
                titlebar-close-icon: url(close.png);
                titlebar-normal-icon: url(undock.png);
            }
            
            QTreeView {
                background-color: white;
                border: 1px solid #e0e0e0;
            }
            
            QTreeView::item:selected {
                background-color: #e3f2fd;
                color: #1976d2;
            }
        """
        
        self.app.setStyleSheet(stylesheet)

    def show_splash(self) -> None:
        """Show splash screen during initialization."""
        if self.app is None:
            return
        
        # Create splash screen
        splash_pixmap = QPixmap(400, 300)
        splash_pixmap.fill(Qt.GlobalColor.white)
        
        self.splash = QSplashScreen(splash_pixmap)
        self.splash.showMessage(
            "Loading Postcard Cleaner...",
            Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignBottom,
            Qt.GlobalColor.gray,
        )
        self.splash.show()
        
        # Process events
        self.app.processEvents()

    def create_window(self) -> bool:
        """
        Create main window.
        
        Returns:
            True if window created successfully
        """
        try:
            self.window = MainWindow(self.config)
            
            # Close splash when window is ready
            if self.splash:
                self.splash.finish(self.window)
            
            self.window.show()
            
            logger.info("Main window created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create main window: {e}")
            return False

    def run(self) -> int:
        """
        Run the application.
        
        Returns:
            Exit code
        """
        if self.app is None:
            if not self.initialize():
                return 1
        
        if self.window is None:
            if not self.create_window():
                return 1
        
        return self.app.exec()

    def quit(self) -> None:
        """Quit the application."""
        if self.app:
            self.app.quit()


def create_app(config: Config) -> PostcardCleanerApp:
    """
    Factory function to create application.
    
    Args:
        config: Application configuration
        
    Returns:
        PostcardCleanerApp instance
    """
    app = PostcardCleanerApp(config)
    app.initialize()
    return app

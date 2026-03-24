"""
Main Window

Primary window for the Postcard Cleaner application.
"""

from pathlib import Path
from typing import Optional, List
from loguru import logger

from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QToolBar,
    QStatusBar,
    QProgressBar,
    QLabel,
    QDockWidget,
    QTreeView,
    QListView,
    QSplitter,
    QFileDialog,
    QMessageBox,
    QTabWidget,
    QStackedWidget,
)
from PyQt6.QtCore import Qt, QSize, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QIcon, QKeySequence, QStandardItemModel, QStandardItem

from src.core.config import Config
from src.core.session import Session, PostcardPair
from src.core.pipeline import Pipeline


class MainWindow(QMainWindow):
    """
    Main application window.
    
    Features:
    - Toolbar with common actions
    - File browser panel
    - Preview panel
    - Processing queue
    - Status bar with progress
    """
    
    def __init__(self, config: Config):
        """
        Initialize main window.
        
        Args:
            config: Application configuration
        """
        super().__init__()
        
        self.config = config
        self.session: Optional[Session] = None
        self.pipeline: Optional[Pipeline] = None
        
        # Window setup
        self._setup_window()
        self._create_actions()
        self._create_menus()
        self._create_toolbar()
        self._create_status_bar()
        self._create_dock_widgets()
        self._create_central_widget()
        
        # Connect signals
        self._connect_signals()
        
        logger.info("Main window initialized")

    def _setup_window(self) -> None:
        """Setup window properties."""
        self.setWindowTitle(
            f"{self.config.get('app.name', 'Postcard Cleaner')} "
            f"v{self.config.get('app.version', '1.0.0')}"
        )
        
        # Default size
        self.resize(1200, 800)
        
        # Restore geometry if saved
        geometry = self.config.get("ui.window_geometry")
        if geometry:
            self.restoreGeometry(bytes.fromhex(geometry))

    def _create_actions(self) -> None:
        """Create application actions."""
        # File actions
        self.action_open_folder = QAction(
            QIcon.fromTheme("folder-open"),
            "Open &Folder...",
            self,
        )
        self.action_open_folder.setShortcut(QKeySequence.StandardKey.Open)
        self.action_open_folder.setStatusTip("Open a folder of images")
        
        self.action_open_files = QAction(
            QIcon.fromTheme("document-open"),
            "Open &Files...",
            self,
        )
        self.action_open_files.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.action_open_files.setStatusTip("Open individual image files")
        
        self.action_save_session = QAction(
            QIcon.fromTheme("document-save"),
            "&Save Session...",
            self,
        )
        self.action_save_session.setShortcut(QKeySequence.StandardKey.Save)
        
        self.action_export = QAction(
            QIcon.fromTheme("document-save-as"),
            "&Export Results...",
            self,
        )
        self.action_export.setShortcut(QKeySequence.StandardKey.SaveAs)
        
        self.action_exit = QAction(
            QIcon.fromTheme("application-exit"),
            "E&xit",
            self,
        )
        self.action_exit.setShortcut(QKeySequence.StandardKey.Quit)
        
        # Processing actions
        self.action_start = QAction(
            QIcon.fromTheme("media-playback-start"),
            "&Start Processing",
            self,
        )
        self.action_start.setShortcut(QKeySequence("F5"))
        self.action_start.setStatusTip("Start batch processing")
        
        self.action_pause = QAction(
            QIcon.fromTheme("media-playback-pause"),
            "&Pause",
            self,
        )
        self.action_pause.setShortcut(QKeySequence("F6"))
        
        self.action_stop = QAction(
            QIcon.fromTheme("media-playback-stop"),
            "&Stop",
            self,
        )
        self.action_stop.setShortcut(QKeySequence("F7"))
        
        # Settings action
        self.action_settings = QAction(
            QIcon.fromTheme("preferences-system"),
            "&Settings...",
            self,
        )
        self.action_settings.setShortcut(QKeySequence("Ctrl+,"))
        
        # Help actions
        self.action_about = QAction(
            QIcon.fromTheme("help-about"),
            "&About",
            self,
        )
        self.action_about.setShortcut(QKeySequence.StandardKey.HelpContents)

    def _create_menus(self) -> None:
        """Create menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.action_open_folder)
        file_menu.addAction(self.action_open_files)
        file_menu.addSeparator()
        file_menu.addAction(self.action_save_session)
        file_menu.addAction(self.action_export)
        file_menu.addSeparator()
        file_menu.addAction(self.action_exit)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addAction(self.action_settings)
        
        # Process menu
        process_menu = menubar.addMenu("&Process")
        process_menu.addAction(self.action_start)
        process_menu.addAction(self.action_pause)
        process_menu.addAction(self.action_stop)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        help_menu.addAction(self.action_about)

    def _create_toolbar(self) -> None:
        """Create main toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setIconSize(QSize(24, 24))
        toolbar.setMovable(False)
        
        toolbar.addAction(self.action_open_folder)
        toolbar.addAction(self.action_open_files)
        toolbar.addSeparator()
        toolbar.addAction(self.action_start)
        toolbar.addAction(self.action_pause)
        toolbar.addAction(self.action_stop)
        toolbar.addSeparator()
        toolbar.addAction(self.action_settings)
        
        self.addToolBar(toolbar)

    def _create_status_bar(self) -> None:
        """Create status bar."""
        status_bar = QStatusBar()
        
        # Status label
        self.status_label = QLabel("Ready")
        status_bar.addWidget(self.status_label, 1)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)
        self.progress_bar.setVisible(False)
        status_bar.addPermanentWidget(self.progress_bar)
        
        # Image count
        self.count_label = QLabel("0 images")
        status_bar.addPermanentWidget(self.count_label)
        
        self.setStatusBar(status_bar)

    def _create_dock_widgets(self) -> None:
        """Create dock widgets."""
        # File browser dock
        file_dock = QDockWidget("Files", self)
        file_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea |
            Qt.DockWidgetArea.RightDockWidgetArea
        )
        
        self.file_model = QStandardItemModel()
        self.file_tree = QTreeView()
        self.file_tree.setModel(self.file_model)
        file_dock.setWidget(self.file_tree)
        
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, file_dock)
        
        # Queue dock
        queue_dock = QDockWidget("Queue", self)
        queue_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea |
            Qt.DockWidgetArea.RightDockWidgetArea
        )
        
        self.queue_list = QListView()
        queue_dock.setWidget(self.queue_list)
        
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, queue_dock)

    def _create_central_widget(self) -> None:
        """Create central widget."""
        # Tab widget for different views
        self.tab_widget = QTabWidget()
        
        # Preview tab
        preview_widget = QWidget()
        preview_layout = QVBoxLayout(preview_widget)
        
        # Preview label
        self.preview_label = QLabel("Select an image to preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("""
            QLabel {
                background-color: #fafafa;
                border: 2px dashed #bdbdbd;
                border-radius: 8px;
                font-size: 16px;
                color: #757575;
            }
        """)
        preview_layout.addWidget(self.preview_label)
        
        self.tab_widget.addTab(preview_widget, "Preview")
        
        # Results tab
        results_widget = QWidget()
        results_layout = QVBoxLayout(results_widget)
        
        self.results_label = QLabel("No results yet")
        self.results_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        results_layout.addWidget(self.results_label)
        
        self.tab_widget.addTab(results_widget, "Results")
        
        self.setCentralWidget(self.tab_widget)

    def _connect_signals(self) -> None:
        """Connect action signals to slots."""
        # File actions
        self.action_open_folder.triggered.connect(self._on_open_folder)
        self.action_open_files.triggered.connect(self._on_open_files)
        self.action_save_session.triggered.connect(self._on_save_session)
        self.action_export.triggered.connect(self._on_export)
        self.action_exit.triggered.connect(self.close)
        
        # Processing actions
        self.action_start.triggered.connect(self._on_start_processing)
        self.action_pause.triggered.connect(self._on_pause_processing)
        self.action_stop.triggered.connect(self._on_stop_processing)
        
        # Settings
        self.action_settings.triggered.connect(self._on_settings)
        
        # Help
        self.action_about.triggered.connect(self._on_about)
        
        # File selection
        self.file_tree.clicked.connect(self._on_file_selected)

    def _on_open_folder(self) -> None:
        """Handle open folder action."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Open Folder",
            "",
            QFileDialog.Option.ShowDirsOnly,
        )
        
        if folder:
            self._load_folder(folder)

    def _on_open_files(self) -> None:
        """Handle open files action."""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Files",
            "",
            "Images (*.jpg *.jpeg *.png *.tif *.tiff);;All Files (*)",
        )
        
        if files:
            self._load_files(files)

    def _on_save_session(self) -> None:
        """Handle save session action."""
        if not self.session:
            QMessageBox.warning(
                self,
                "No Session",
                "No active session to save.",
            )
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Session",
            "",
            "Session Files (*.json);;All Files (*)",
        )
        
        if path:
            self.session.save(path)
            self.status_label.setText(f"Session saved: {path}")

    def _on_export(self) -> None:
        """Handle export action."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Export to Folder",
            "",
            QFileDialog.Option.ShowDirsOnly,
        )
        
        if folder:
            self.status_label.setText(f"Exporting to: {folder}")
            # Export logic would go here

    def _on_start_processing(self) -> None:
        """Handle start processing action."""
        if not self.session:
            QMessageBox.warning(
                self,
                "No Images",
                "Please open a folder or files first.",
            )
            return
        
        self.status_label.setText("Processing...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        
        # Processing would start here
        # For now, just show a message
        QMessageBox.information(
            self,
            "Processing",
            "Processing would start here.\n\n"
            "This is a placeholder - the full implementation "
            "would process all images through the pipeline.",
        )

    def _on_pause_processing(self) -> None:
        """Handle pause processing action."""
        self.status_label.setText("Paused")

    def _on_stop_processing(self) -> None:
        """Handle stop processing action."""
        self.status_label.setText("Stopped")
        self.progress_bar.setVisible(False)

    def _on_settings(self) -> None:
        """Handle settings action."""
        QMessageBox.information(
            self,
            "Settings",
            "Settings dialog would open here.",
        )

    def _on_about(self) -> None:
        """Handle about action."""
        QMessageBox.about(
            self,
            "About Postcard Cleaner",
            f"<h2>Postcard Cleaner</h2>"
            f"<p>Version {self.config.get('app.version', '1.0.0')}</p>"
            f"<p>AI-powered tool for removing handwritten numbers "
            f"from postcard images.</p>"
            f"<p>&copy; 2024 PostcardCleaner</p>"
            f"<hr>"
            f"<p><b>Features:</b></p>"
            f"<ul>"
            f"<li>YOLOv8-OBB postcard detection</li>"
            f"<li>Intelligent front/back pairing</li>"
            f"<li>LaMa AI inpainting</li>"
            f"<li>Batch processing</li>"
            f"</ul>",
        )

    def _on_file_selected(self, index) -> None:
        """Handle file selection."""
        item = self.file_model.itemFromIndex(index)
        if item:
            path = item.data(Qt.ItemDataRole.UserRole)
            if path:
                self._preview_file(path)

    def _load_folder(self, folder_path: str) -> None:
        """Load images from folder."""
        folder = Path(folder_path)
        image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        
        images = [
            str(p) for p in folder.iterdir()
            if p.suffix.lower() in image_extensions
        ]
        
        self._load_files(images)

    def _load_files(self, file_paths: List[str]) -> None:
        """Load image files."""
        self.file_model.clear()
        self.file_model.setHorizontalHeaderLabels(["Files"])
        
        root_item = self.file_model.invisibleRootItem()
        
        for path in sorted(file_paths):
            item = QStandardItem(Path(path).name)
            item.setData(path, Qt.ItemDataRole.UserRole)
            root_item.appendRow(item)
        
        self.count_label.setText(f"{len(file_paths)} images")
        self.status_label.setText(f"Loaded {len(file_paths)} images")
        
        # Create session
        self.session = Session(
            input_folder=str(Path(file_paths[0]).parent) if file_paths else "",
        )

    def _preview_file(self, path: str) -> None:
        """Preview a file."""
        from PyQt6.QtGui import QPixmap
        
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            # Scale to fit
            scaled = pixmap.scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview_label.setPixmap(scaled)
        else:
            self.preview_label.setText("Failed to load image")

    def closeEvent(self, event) -> None:
        """Handle window close event."""
        # Save geometry
        geometry = self.saveGeometry().toHex().data().decode()
        self.config.set("ui.window_geometry", geometry)
        
        # Check for unsaved changes
        if self.session and self.session.status == "processing":
            reply = QMessageBox.question(
                self,
                "Processing in Progress",
                "Processing is still in progress. Stop and exit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            
            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return
        
        event.accept()
        logger.info("Application closed")

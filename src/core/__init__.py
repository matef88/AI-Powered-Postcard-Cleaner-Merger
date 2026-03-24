"""
Core module initialization and data models.

Exports:
    PostcardCleanerError: Base exception class
    ConfigurationError: Configuration error
    ModelLoadError: Model loading error
    ProcessingError: Processing error
    GPUError: GPU-related error
    DetectionError: Detection error
    OCRError: OCR error
    InpaintingError: Inpainting error
    ValidationError: Validation error
"""

from src.core.exceptions import (
    PostcardCleanerError,
)

from src.core.config import Config
from src.core.pipeline import Pipeline, PipelineStage, PipelineResult
from src.core.manager import PipelineManager, ProcessingMode, JobItem
from src.core.session import Session, ImageResult, ProcessingStatus
from src.core.alignment import AlignmentEngine
from src.core.texture import TextureEngine, MarginConfig, MarginType
from src.core.merger import ImageMerger

from src.detection.models import NumberType, PostcardSide

from src.detection.detector import NumberSegmentor
from src.detection.postcard_detector import PostcardDetector as YOLOPostcardDetector
from src.detection.preprocessor import preprocess_image, postprocess_detections
from src.formatting.extractor import PostcardExtractor
from src.formatting.merger import PostcardMerger
from src.formatting.margins import MarginApplicator, MarginTemplate, MarginStyle
from src.inpainting.inpainter import Inpainter
from src.inpainting.mask_generator import MaskGenerator
from src.inpainting.background_analyzer import BackgroundAnalyzer
from src.pairing.matcher import PostcardMatcher, create_matcher_from_config
from src.pairing.scorer import PairScorer, ScoringWeights
from src.pairing.models import DetectedPostcard, PostcardPair, PairingResult, Orphan
 from src.ocr.recognizer import OCRRecognizer
from src.ocr.number_filter import NumberFilter
from src.gpu.directml_runtime import DirectMLRuntime
from src.gpu.memory_manager import GPUMemoryManager
from src.gpu.batch_processor import BatchProcessor
from src.utils.image_utils import load_image, save_image, resize_image
 from src.utils.geometry import (
    calculate_iou,
    calculate_overlap,
    point_in_bbox,
    clamp_bbox,
)
from src.utils.logging_utils import setup_logging

 get_log_file

 from src.database.connection import Database
from src.database.models import init_db

 from src.gui.app import PostcardCleanerApp
from src.gui.main_window_v2 import MainWindowV2
from src.gui.widgets.image_viewer import ImageViewer
from src.gui.widgets.thumbnail_grid import ThumbnailGrid
from src.gui.widgets.file_browser import FileBrowser
from src.gui.widgets.detection_list import DetectionList
from src.gui.widgets.preview_canvas import PreviewCanvas
from src.gui.widgets.dashboard import Dashboard
from src.gui.widgets.margin_control import MarginControl
from src.gui.workers.processing_worker import ProcessingWorker
from src.gui.dialogs.settings_dialog import SettingsDialog
from src.gui.dialogs.review_dialog import ReviewDialog


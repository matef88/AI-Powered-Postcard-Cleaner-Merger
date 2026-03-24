"""
Detection module for Postcard Cleaner.

Exports:
    NumberSegmentor: Number detection and segmentation
    PostcardDetector: Postcard detection with OBB
    Detection models: BoundingBox, DetectionResult, SegmentationResult
"""

from src.detection.detector import NumberSegmentor
from src.detection.postcard_detector import PostcardDetector
from src.detection.models import (
    BoundingBox,
    DetectionResult,
    SegmentationResult,
    NumberType,
    PostcardSide,
    POSTCARD_CLASS_MAP,
)
from src.detection.preprocessor import (
    preprocess_image,
    postprocess_detections,
    postprocess_segmentation,
)

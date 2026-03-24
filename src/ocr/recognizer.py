"""
Number Recognizer

OCR-based number recognition for postcard processing.
"""

import numpy as np
from typing import List, Optional, Tuple
from loguru import logger

from src.core.config import Config
from src.core.session import Detection
from src.ocr.models import OCRResult, RecognizedNumber
from src.ocr.number_filter import NumberFilter


class NumberRecognizer:
    """
    OCR-based number recognition.
    
    Uses YOLOv8-seg for number detection and optional OCR
    for digit recognition.
    
    Features:
    - Number detection with classification
    - Optional OCR digit recognition
    - Number validation and filtering
    """
    
    def __init__(self, config: Config):
        """
        Initialize number recognizer.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.number_filter = NumberFilter(config)
        
        # Configuration
        self.confidence_threshold = config.get("ocr.confidence_threshold", 0.5)
        self.enable_ocr = config.get("ocr.enabled", False)
        
        # Model paths
        self.model_path = config.get(
            "ocr.model_path",
            "models/number_yolov8_seg.onnx"
        )
        
        self._initialized = False
        self._model = None

    def _ensure_initialized(self) -> None:
        """Lazy initialization."""
        if self._initialized:
            return
        
        # Initialize model if needed
        self._initialized = True

    def recognize(
        self,
        image: np.ndarray,
        detections: Optional[List[Detection]] = None,
    ) -> OCRResult:
        """
        Recognize numbers in an image.
        
        Args:
            image: Input image
            detections: Optional pre-detected number regions
            
        Returns:
            OCRResult with recognized numbers
        """
        self._ensure_initialized()
        
        import time
        start_time = time.time()
        
        result = OCRResult()
        
        # Use provided detections or detect numbers
        if detections is None:
            detections = self._detect_numbers(image)
        
        # Process each detection
        for det in detections:
            number = self._process_detection(image, det)
            
            if number:
                result.numbers.append(number)
        
        # Apply filtering
        result.numbers = self.number_filter.filter(result.numbers)
        
        # Detect sequences
        result.sequences = self._detect_sequences(result.numbers)
        
        result.processing_time = time.time() - start_time
        
        return result

    def _detect_numbers(self, image: np.ndarray) -> List[Detection]:
        """
        Detect number regions in image.
        
        Args:
            image: Input image
            
        Returns:
            List of number detections
        """
        # This would use YOLOv8-seg for detection
        # For now, return empty list
        return []

    def _process_detection(
        self,
        image: np.ndarray,
        detection: Detection,
    ) -> Optional[RecognizedNumber]:
        """
        Process a single detection.
        
        Args:
            image: Source image
            detection: Number detection
            
        Returns:
            RecognizedNumber or None
        """
        # Extract number type from attributes
        number_type = detection.attributes.get("number_type", "unknown")
        
        # Get confidence
        confidence = detection.bbox.confidence
        
        # If OCR is enabled, recognize digits
        value = ""
        if self.enable_ocr:
            value = self._recognize_digits(image, detection)
        
        return RecognizedNumber(
            value=value,
            confidence=confidence,
            bbox=detection.bbox,
            number_type=number_type,
        )

    def _recognize_digits(
        self,
        image: np.ndarray,
        detection: Detection,
    ) -> str:
        """
        Recognize digits in a detection region.
        
        Args:
            image: Source image
            detection: Detection with bbox
            
        Returns:
            Recognized digit string
        """
        import cv2
        
        # Extract region
        bbox = detection.bbox
        x, y = int(bbox.x), int(bbox.y)
        w, h = int(bbox.width), int(bbox.height)
        
        # Clip to image bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, image.shape[1] - x)
        h = min(h, image.shape[0] - y)
        
        if w <= 0 or h <= 0:
            return ""
        
        region = image[y:y+h, x:x+w]
        
        # Preprocess for OCR
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # OCR would go here
        # For now, return empty string
        
        return ""

    def _detect_sequences(
        self,
        numbers: List[RecognizedNumber],
    ) -> List[List[RecognizedNumber]]:
        """
        Detect number sequences.
        
        Args:
            numbers: List of recognized numbers
            
        Returns:
            List of number sequences
        """
        if not numbers:
            return []
        
        sequences = []
        
        # Sort by position (top-to-bottom, left-to-right)
        sorted_numbers = sorted(
            numbers,
            key=lambda n: (n.bbox.y if n.bbox else 0, n.bbox.x if n.bbox else 0)
        )
        
        # Try to find sequential numbers
        current_sequence = []
        
        for number in sorted_numbers:
            try:
                value = int(number.value)
                
                if not current_sequence:
                    current_sequence = [number]
                elif value == int(current_sequence[-1].value) + 1:
                    current_sequence.append(number)
                else:
                    if len(current_sequence) >= 2:
                        sequences.append(current_sequence)
                    current_sequence = [number]
                    
            except (ValueError, AttributeError):
                if len(current_sequence) >= 2:
                    sequences.append(current_sequence)
                current_sequence = []
        
        if len(current_sequence) >= 2:
            sequences.append(current_sequence)
        
        return sequences

    def __repr__(self) -> str:
        """String representation."""
        return f"NumberRecognizer(ocr_enabled={self.enable_ocr})"

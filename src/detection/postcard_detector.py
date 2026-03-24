"""
Postcard Detector - Stage 1

YOLOv8-OBB based postcard detection with front/back classification.
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass
from loguru import logger

from src.core.config import Config
from src.core.exceptions import ModelLoadError, DetectionError
from src.core.session import BoundingBox, Detection, ImageResult
from src.detection.models import DetectionModel
from src.detection.preprocessor import ImagePreprocessor


@dataclass
class PostcardDetection:
    """Represents a detected postcard."""
    bbox: BoundingBox
    is_front: bool
    confidence: float
    rotation_angle: float = 0.0
    corners: Optional[np.ndarray] = None  # 4 corner points for perspective

    @property
    def class_name(self) -> str:
        """Get class name."""
        return "front" if self.is_front else "back"


class PostcardDetector:
    """
    Stage 1: Postcard Detection
    
    Uses YOLOv8-OBB (Oriented Bounding Box) model to detect postcards
    in scanner images and classify them as front or back.
    
    Features:
    - Oriented bounding box detection for rotated postcards
    - Front/back classification
    - Automatic rotation correction
    - Confidence filtering
    - NMS (Non-Maximum Suppression)
    """

    # Class ID mapping
    CLASS_FRONT = 0
    CLASS_BACK = 1

    def __init__(self, config: Config):
        """
        Initialize postcard detector.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.model: Optional[DetectionModel] = None
        self.preprocessor = ImagePreprocessor(config)
        
        # Configuration
        self.confidence_threshold = config.get("detection.confidence_threshold", 0.5)
        self.nms_threshold = config.get("detection.nms_threshold", 0.45)
        self.max_detections = config.get("detection.max_detections", 100)
        self.input_size = config.get("detection.input_size", 640)
        
        # Model paths
        self.model_path = config.get(
            "detection.postcard_model",
            "models/postcard_yolov8_obb.onnx"
        )
        
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Lazy initialization of model."""
        if self._initialized:
            return
            
        try:
            logger.info(f"Loading postcard detection model: {self.model_path}")
            
            self.model = DetectionModel(
                model_path=self.model_path,
                input_size=self.input_size,
                config=self.config,
            )
            
            self._initialized = True
            logger.info("Postcard detection model loaded successfully")
            
        except Exception as e:
            raise ModelLoadError(f"Failed to load postcard detection model: {e}")

    def detect(
        self,
        image: np.ndarray,
        image_path: Optional[str] = None,
    ) -> List[PostcardDetection]:
        """
        Detect postcards in an image.
        
        Args:
            image: Input image (BGR format)
            image_path: Optional path for logging
            
        Returns:
            List of PostcardDetection objects
        """
        self._ensure_initialized()
        
        try:
            # Preprocess image
            preprocessed = self.preprocessor.preprocess(
                image,
                target_size=self.input_size,
            )
            
            # Run inference
            outputs = self.model.predict(preprocessed.image)
            
            # Parse OBB outputs
            detections = self._parse_obb_outputs(
                outputs,
                preprocessed.scale,
                preprocessed.padding,
                image.shape[:2],
            )
            
            # Apply confidence filtering
            detections = [
                d for d in detections
                if d.confidence >= self.confidence_threshold
            ]
            
            # Apply NMS
            detections = self._apply_nms(detections)
            
            # Limit detections
            detections = detections[:self.max_detections]
            
            logger.debug(
                f"Detected {len(detections)} postcards in "
                f"{image_path or 'image'}"
            )
            
            return detections
            
        except Exception as e:
            raise DetectionError(f"Postcard detection failed: {e}")

    def detect_from_path(self, image_path: str) -> List[PostcardDetection]:
        """
        Detect postcards from an image file path.
        
        Args:
            image_path: Path to image file
            
        Returns:
            List of PostcardDetection objects
        """
        # Handle Unicode paths on Windows
        image = self._read_image_unicode(image_path)
        
        if image is None:
            raise DetectionError(f"Failed to load image: {image_path}")
        
        return self.detect(image, image_path)

    def _read_image_unicode(self, path: str) -> Optional[np.ndarray]:
        """
        Read image with Unicode path support.
        
        Args:
            path: Image path (may contain Unicode characters)
            
        Returns:
            Image array or None if failed
        """
        try:
            # Use numpy for Unicode path support on Windows
            with open(path, "rb") as f:
                data = np.frombuffer(f.read(), dtype=np.uint8)
            
            import cv2
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
            
        except Exception as e:
            logger.error(f"Failed to read image {path}: {e}")
            return None

    def _parse_obb_outputs(
        self,
        outputs: np.ndarray,
        scale: float,
        padding: Tuple[int, int],
        original_shape: Tuple[int, int],
    ) -> List[PostcardDetection]:
        """
        Parse YOLOv8-OBB outputs.
        
        Args:
            outputs: Raw model outputs
            scale: Preprocessing scale factor
            padding: Preprocessing padding (x, y)
            original_shape: Original image shape (height, width)
            
        Returns:
            List of PostcardDetection objects
        """
        detections = []
        
        # YOLOv8-OBB output format: [x, y, w, h, angle, conf, class]
        # or [cx, cy, w, h, angle, conf, class_id]
        
        if outputs is None or len(outputs) == 0:
            return detections
        
        # Handle different output formats
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]  # Take first output
        
        # Transpose if needed (shape: [num_detections, 7])
        if outputs.shape[0] == 7 and len(outputs.shape) == 2:
            outputs = outputs.T
        
        for detection in outputs:
            if len(detection) < 7:
                continue
            
            # Extract values
            cx, cy, w, h, angle, conf, class_id = detection[:7]
            
            # Transform coordinates back to original image space
            cx = (cx - padding[0]) / scale
            cy = (cy - padding[1]) / scale
            w = w / scale
            h = h / scale
            
            # Create bounding box
            bbox = BoundingBox(
                x=cx - w / 2,
                y=cy - h / 2,
                width=w,
                height=h,
                angle=float(angle),
                confidence=float(conf),
                class_id=int(class_id),
            )
            
            # Determine front/back
            is_front = int(class_id) == self.CLASS_FRONT
            
            # Calculate corner points for perspective transform
            corners = self._calculate_corners(bbox)
            
            detections.append(PostcardDetection(
                bbox=bbox,
                is_front=is_front,
                confidence=float(conf),
                rotation_angle=float(angle),
                corners=corners,
            ))
        
        return detections

    def _calculate_corners(self, bbox: BoundingBox) -> np.ndarray:
        """
        Calculate corner points from oriented bounding box.
        
        Args:
            bbox: Oriented bounding box
            
        Returns:
            Array of 4 corner points (4, 2)
        """
        cx = bbox.x + bbox.width / 2
        cy = bbox.y + bbox.height / 2
        angle_rad = np.radians(bbox.angle)
        
        # Half dimensions
        hw = bbox.width / 2
        hh = bbox.height / 2
        
        # Rotation matrix
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Calculate corners
        corners = np.array([
            [-hw, -hh],
            [hw, -hh],
            [hw, hh],
            [-hw, hh],
        ])
        
        # Rotate and translate
        rotation_matrix = np.array([
            [cos_a, -sin_a],
            [sin_a, cos_a],
        ])
        
        corners = corners @ rotation_matrix.T
        corners += [cx, cy]
        
        return corners

    def _apply_nms(
        self,
        detections: List[PostcardDetection],
    ) -> List[PostcardDetection]:
        """
        Apply Non-Maximum Suppression.
        
        Args:
            detections: List of detections
            
        Returns:
            Filtered list of detections
        """
        if len(detections) <= 1:
            return detections
        
        # Sort by confidence
        detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        
        keep = []
        
        for det in detections:
            should_keep = True
            
            for kept in keep:
                # Only apply NMS within same class
                if det.is_front == kept.is_front:
                    iou = self._calculate_rotated_iou(det.bbox, kept.bbox)
                    
                    if iou > self.nms_threshold:
                        should_keep = False
                        break
            
            if should_keep:
                keep.append(det)
        
        return keep

    def _calculate_rotated_iou(
        self,
        bbox1: BoundingBox,
        bbox2: BoundingBox,
    ) -> float:
        """
        Calculate IoU for rotated bounding boxes.
        
        Uses polygon intersection for accurate calculation.
        
        Args:
            bbox1: First bounding box
            bbox2: Second bounding box
            
        Returns:
            IoU value (0.0 to 1.0)
        """
        try:
            import cv2
            
            # Get corner points
            corners1 = self._calculate_corners(bbox1).astype(np.float32)
            corners2 = self._calculate_corners(bbox2).astype(np.float32)
            
            # Calculate areas
            area1 = cv2.contourArea(corners1)
            area2 = cv2.contourArea(corners2)
            
            if area1 <= 0 or area2 <= 0:
                return 0.0
            
            # Calculate intersection
            ret, intersection = cv2.intersectConvexConvex(
                corners1.reshape(1, -1, 2),
                corners2.reshape(1, -1, 2),
            )
            
            if ret > 0:
                intersection_area = cv2.contourArea(intersection)
                union_area = area1 + area2 - intersection_area
                
                return intersection_area / union_area if union_area > 0 else 0.0
            
            return 0.0
            
        except Exception:
            # Fallback to axis-aligned IoU
            return bbox1.iou(bbox2)

    def process_image_result(
        self,
        image_path: str,
    ) -> ImageResult:
        """
        Process an image and return ImageResult.
        
        Args:
            image_path: Path to image file
            
        Returns:
            ImageResult with detections
        """
        detections = self.detect_from_path(image_path)
        
        # Convert to Detection objects
        image_detections = []
        for det in detections:
            image_detections.append(Detection(
                bbox=det.bbox,
                class_name=det.class_name,
                attributes={
                    "is_front": det.is_front,
                    "rotation_angle": det.rotation_angle,
                },
            ))
        
        return ImageResult(
            path=image_path,
            detections=image_detections,
            processed=True,
        )

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"PostcardDetector("
            f"confidence={self.confidence_threshold}, "
            f"nms={self.nms_threshold})"
        )

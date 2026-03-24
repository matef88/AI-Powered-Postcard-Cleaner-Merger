"""
Data models for detection results.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from enum import Enum


class NumberType(Enum):
    """Classification of detected number type."""
    PENCIL = "pencil"       # Handwritten in pencil (removable)
    PEN = "pen"             # Handwritten in pen (keep)
    PRINTED = "printed"     # Machine printed (keep)
    UNKNOWN = "unknown"     # Unclassified


class PostcardSide(Enum):
    """Postcard side classification."""
    FRONT = "front"
    BACK = "back"
    UNKNOWN = "unknown"


# Class name to PostcardSide mapping
POSTCARD_CLASS_MAP = {
    "postcard_front": PostcardSide.FRONT,
    "postcard_back": PostcardSide.BACK,
    "front": PostcardSide.FRONT,
    "back": PostcardSide.BACK,
}


@dataclass
class BoundingBox:
    """
    Bounding box for a detected object.

    Supports both axis-aligned (AABB) and oriented (OBB) bounding boxes.
    """
    x: int
    y: int
    width: int
    height: int
    confidence: float = 0.0
    class_id: int = 0
    class_name: str = ""
    obb_points: Optional[np.ndarray] = None  # (4, 2) array for OBB corners
    angle: Optional[float] = None  # Rotation angle in degrees

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Get as (x, y, width, height) tuple."""
        return (self.x, self.y, self.width, self.height)

    @property
    def area(self) -> int:
        """Calculate bounding box area."""
        return self.width * self.height

    @property
    def center(self) -> Tuple[int, int]:
        """Calculate center point."""
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def aspect_ratio(self) -> float:
        """Calculate aspect ratio (width / height)."""
        if self.height == 0:
            return 0.0
        return self.width / self.height

    @classmethod
    def from_xyxy(
        cls,
        x1: int, y1: int, x2: int, y2: int,
        confidence: float = 0.0,
        class_id: int = 0,
        class_name: str = "",
    ) -> 'BoundingBox':
        """Create from (x1, y1, x2, y2) format."""
        return cls(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
            confidence=confidence,
            class_id=class_id,
            class_name=class_name,
        )

    @classmethod
    def from_obb(
        cls,
        points: np.ndarray,
        confidence: float = 0.0,
        class_id: int = 0,
        class_name: str = "",
    ) -> 'BoundingBox':
        """
        Create from oriented bounding box points.

        Args:
            points: (4, 2) array of corner points
            confidence: Detection confidence
            class_id: Class ID
            class_name: Class name

        Returns:
            BoundingBox with OBB data
        """
        # Calculate axis-aligned bbox from points
        x_coords = points[:, 0]
        y_coords = points[:, 1]

        x1 = int(np.min(x_coords))
        y1 = int(np.min(y_coords))
        x2 = int(np.max(x_coords))
        y2 = int(np.max(y_coords))

        # Calculate angle from first edge
        angle = np.degrees(np.arctan2(
            points[1, 1] - points[0, 1],
            points[1, 0] - points[0, 0]
        ))

        return cls(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
            confidence=confidence,
            class_id=class_id,
            class_name=class_name,
            obb_points=points.astype(np.float32),
            angle=float(angle),
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "angle": self.angle,
        }


@dataclass
class DetectionResult:
    """Result of postcard detection (Stage 1)."""
    boxes: List[BoundingBox] = field(default_factory=list)
    image_shape: Tuple[int, ...] = (0, 0, 3)
    inference_time_ms: float = 0.0

    @property
    def num_detections(self) -> int:
        """Number of detections."""
        return len(self.boxes)

    def get_boxes_by_class(self, class_name: str) -> List[BoundingBox]:
        """Filter boxes by class name."""
        return [b for b in self.boxes if b.class_name == class_name]

    def get_fronts(self) -> List[BoundingBox]:
        """Get all postcard front detections."""
        return self.get_boxes_by_class("postcard_front")

    def get_backs(self) -> List[BoundingBox]:
        """Get all postcard back detections."""
        return self.get_boxes_by_class("postcard_back")


@dataclass
class SegmentationResult:
    """Result of number segmentation (Stage 4)."""
    boxes: List[BoundingBox] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)
    combined_mask: Optional[np.ndarray] = None
    image_shape: Tuple[int, ...] = (0, 0, 3)
    inference_time_ms: float = 0.0

    @property
    def num_detections(self) -> int:
        """Number of detections."""
        return len(self.boxes)

    def get_mask_for_box(self, box_idx: int) -> Optional[np.ndarray]:
        """Get mask for a specific box."""
        if 0 <= box_idx < len(self.masks):
            return self.masks[box_idx]
        return None

    def get_pencil_masks(self) -> List[Tuple[int, np.ndarray]]:
        """Get all pencil number masks with their indices."""
        result = []
        for idx, box in enumerate(self.boxes):
            if box.class_name == "pencil_number" and idx < len(self.masks):
                result.append((idx, self.masks[idx]))
        return result

    def get_combined_pencil_mask(self) -> Optional[np.ndarray]:
        """Get combined mask of all pencil numbers."""
        pencil_masks = self.get_pencil_masks()
        if not pencil_masks:
            return None

        combined = np.zeros(self.image_shape[:2], dtype=np.uint8)
        for _, mask in pencil_masks:
            combined = np.maximum(combined, mask)
        return combined

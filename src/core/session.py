"""
Session State Management

Dataclasses for managing session state, postcard pairs, and processing results.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import json

from src.core.exceptions import ValidationError


@dataclass
class BoundingBox:
    """Represents a bounding box with rotation support."""
    x: float
    y: float
    width: float
    height: float
    angle: float = 0.0  # Rotation angle in degrees
    confidence: float = 1.0
    class_id: int = 0
    class_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "angle": self.angle,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoundingBox":
        """Create from dictionary representation."""
        return cls(
            x=data["x"],
            y=data["y"],
            width=data["width"],
            height=data["height"],
            angle=data.get("angle", 0.0),
            confidence=data.get("confidence", 1.0),
            class_id=data.get("class_id", 0),
            class_name=data.get("class_name", ""),
        )

    @property
    def center(self) -> tuple:
        """Get center point of bounding box."""
        return (self.x + self.width / 2, self.y + self.height / 2)

    @property
    def area(self) -> float:
        """Get area of bounding box."""
        return self.width * self.height

    def iou(self, other: "BoundingBox") -> float:
        """Calculate Intersection over Union with another bounding box."""
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.width, other.x + other.width)
        y2 = min(self.y + self.height, other.y + other.height)

        if x2 < x1 or y2 < y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        union = self.area + other.area - intersection

        return intersection / union if union > 0 else 0.0


@dataclass
class Detection:
    """Represents a single detection result."""
    bbox: BoundingBox
    mask: Optional[Any] = None  # Binary mask for segmentation
    class_name: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "bbox": self.bbox.to_dict(),
            "class_name": self.class_name,
            "attributes": self.attributes,
        }


@dataclass
class ImageResult:
    """Represents processing results for a single image."""
    path: str
    detections: List[Detection] = field(default_factory=list)
    extracted_path: Optional[str] = None
    deskewed_path: Optional[str] = None
    processed: bool = False
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "path": self.path,
            "detections": [d.to_dict() for d in self.detections],
            "extracted_path": self.extracted_path,
            "deskewed_path": self.deskewed_path,
            "processed": self.processed,
            "error": self.error,
            "metadata": self.metadata,
        }


@dataclass
class PostcardPair:
    """Represents a paired front/back postcard with processing results."""
    front: Optional[ImageResult] = None
    back: Optional[ImageResult] = None
    pair_id: int = 0
    pair_confidence: float = 0.0
    output_path: Optional[str] = None
    inpainted_path: Optional[str] = None
    processing_mode: str = "full"  # full, merge, expand, clean
    status: str = "pending"  # pending, processing, completed, error
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        """Check if pair has both front and back images."""
        return self.front is not None and self.back is not None

    @property
    def has_numbers(self) -> bool:
        """Check if back image has detected numbers."""
        if self.back is None:
            return False
        return len(self.back.detections) > 0

    @property
    def front_path(self) -> Optional[str]:
        """Get front image path."""
        return self.front.path if self.front else None

    @property
    def back_path(self) -> Optional[str]:
        """Get back image path."""
        return self.back.path if self.back else None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "front": self.front.to_dict() if self.front else None,
            "back": self.back.to_dict() if self.back else None,
            "pair_id": self.pair_id,
            "pair_confidence": self.pair_confidence,
            "output_path": self.output_path,
            "inpainted_path": self.inpainted_path,
            "processing_mode": self.processing_mode,
            "status": self.status,
            "error": self.error,
            "metadata": self.metadata,
        }


@dataclass
class Session:
    """
    Represents a complete processing session.
    
    A session contains all postcard pairs, their processing results,
    and session-level metadata.
    """
    id: str = ""
    name: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    input_folder: str = ""
    output_folder: str = ""
    postcards: List[PostcardPair] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    statistics: Dict[str, Any] = field(default_factory=dict)
    status: str = "created"  # created, processing, completed, error

    def __post_init__(self):
        """Initialize session ID if not provided."""
        if not self.id:
            self.id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def add_postcard(self, pair: PostcardPair) -> None:
        """Add a postcard pair to the session."""
        pair.pair_id = len(self.postcards)
        self.postcards.append(pair)
        self.updated_at = datetime.now()

    def get_postcard(self, pair_id: int) -> Optional[PostcardPair]:
        """Get a postcard pair by ID."""
        for pair in self.postcards:
            if pair.pair_id == pair_id:
                return pair
        return None

    def remove_postcard(self, pair_id: int) -> bool:
        """Remove a postcard pair by ID."""
        for i, pair in enumerate(self.postcards):
            if pair.pair_id == pair_id:
                self.postcards.pop(i)
                self.updated_at = datetime.now()
                return True
        return False

    def update_statistics(self) -> None:
        """Update session statistics."""
        total = len(self.postcards)
        completed = sum(1 for p in self.postcards if p.status == "completed")
        errors = sum(1 for p in self.postcards if p.status == "error")
        pending = sum(1 for p in self.postcards if p.status == "pending")
        processing = sum(1 for p in self.postcards if p.status == "processing")

        self.statistics = {
            "total": total,
            "completed": completed,
            "errors": errors,
            "pending": pending,
            "processing": processing,
            "success_rate": completed / total if total > 0 else 0.0,
        }

    @property
    def progress(self) -> float:
        """Get processing progress as percentage."""
        if not self.postcards:
            return 0.0
        completed = sum(1 for p in self.postcards if p.status in ("completed", "error"))
        return (completed / len(self.postcards)) * 100

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "input_folder": self.input_folder,
            "output_folder": self.output_folder,
            "postcards": [p.to_dict() for p in self.postcards],
            "config": self.config,
            "statistics": self.statistics,
            "status": self.status,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Session":
        """Create from dictionary representation."""
        session = cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else datetime.now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if "updated_at" in data else datetime.now(),
            input_folder=data.get("input_folder", ""),
            output_folder=data.get("output_folder", ""),
            config=data.get("config", {}),
            statistics=data.get("statistics", {}),
            status=data.get("status", "created"),
        )

        # Restore postcards
        for pc_data in data.get("postcards", []):
            pair = PostcardPair(
                pair_id=pc_data.get("pair_id", 0),
                pair_confidence=pc_data.get("pair_confidence", 0.0),
                output_path=pc_data.get("output_path"),
                inpainted_path=pc_data.get("inpainted_path"),
                processing_mode=pc_data.get("processing_mode", "full"),
                status=pc_data.get("status", "pending"),
                error=pc_data.get("error"),
                metadata=pc_data.get("metadata", {}),
            )

            if pc_data.get("front"):
                pair.front = ImageResult(
                    path=pc_data["front"]["path"],
                    detections=[
                        Detection(
                            bbox=BoundingBox.from_dict(d["bbox"]),
                            class_name=d.get("class_name", ""),
                            attributes=d.get("attributes", {}),
                        )
                        for d in pc_data["front"].get("detections", [])
                    ],
                    extracted_path=pc_data["front"].get("extracted_path"),
                    deskewed_path=pc_data["front"].get("deskewed_path"),
                    processed=pc_data["front"].get("processed", False),
                    error=pc_data["front"].get("error"),
                    metadata=pc_data["front"].get("metadata", {}),
                )

            if pc_data.get("back"):
                pair.back = ImageResult(
                    path=pc_data["back"]["path"],
                    detections=[
                        Detection(
                            bbox=BoundingBox.from_dict(d["bbox"]),
                            class_name=d.get("class_name", ""),
                            attributes=d.get("attributes", {}),
                        )
                        for d in pc_data["back"].get("detections", [])
                    ],
                    extracted_path=pc_data["back"].get("extracted_path"),
                    deskewed_path=pc_data["back"].get("deskewed_path"),
                    processed=pc_data["back"].get("processed", False),
                    error=pc_data["back"].get("error"),
                    metadata=pc_data["back"].get("metadata", {}),
                )

            session.postcards.append(pair)

        return session

    @classmethod
    def from_json(cls, json_str: str) -> "Session":
        """Create from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def save(self, path: str) -> None:
        """Save session to file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: str) -> "Session":
        """Load session from file."""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_json(f.read())


@dataclass
class PipelineResult:
    """Result of pipeline processing."""
    session: Session
    postcards: List[PostcardPair] = field(default_factory=list)
    total_images: int = 0
    processed_images: int = 0
    errors: List[str] = field(default_factory=list)
    processing_time: float = 0.0

    @property
    def success(self) -> bool:
        """Check if processing was successful."""
        return len(self.errors) == 0

    @property
    def success_rate(self) -> float:
        """Get success rate as percentage."""
        if self.total_images == 0:
            return 0.0
        return (self.processed_images / self.total_images) * 100

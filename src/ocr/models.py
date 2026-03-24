"""
OCR Models

Data models for OCR results and recognized numbers.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np


@dataclass
class RecognizedNumber:
    """Represents a recognized number from OCR."""
    value: str
    confidence: float
    bbox: Optional[Any] = None  # BoundingBox
    number_type: str = "unknown"  # pencil, pen, printed
    
    # OCR details
    character_confidences: List[float] = field(default_factory=list)
    is_valid: bool = True
    validation_message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "value": self.value,
            "confidence": self.confidence,
            "number_type": self.number_type,
            "character_confidences": self.character_confidences,
            "is_valid": self.is_valid,
            "validation_message": self.validation_message,
        }


@dataclass
class OCRResult:
    """Result of OCR processing."""
    numbers: List[RecognizedNumber] = field(default_factory=list)
    raw_text: str = ""
    processing_time: float = 0.0
    
    # Detected sequences
    sequences: List[List[RecognizedNumber]] = field(default_factory=list)
    
    @property
    def count(self) -> int:
        """Get number of recognized numbers."""
        return len(self.numbers)
    
    @property
    def valid_numbers(self) -> List[RecognizedNumber]:
        """Get only valid numbers."""
        return [n for n in self.numbers if n.is_valid]
    
    @property
    def values(self) -> List[str]:
        """Get all number values."""
        return [n.value for n in self.numbers]
    
    def get_by_type(self, number_type: str) -> List[RecognizedNumber]:
        """Get numbers by type."""
        return [n for n in self.numbers if n.number_type == number_type]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "numbers": [n.to_dict() for n in self.numbers],
            "raw_text": self.raw_text,
            "processing_time": self.processing_time,
            "count": self.count,
            "valid_count": len(self.valid_numbers),
        }


@dataclass
class NumberSequence:
    """Represents a sequence of numbers (e.g., 1, 2, 3...)."""
    numbers: List[RecognizedNumber]
    start_value: int
    end_value: int
    is_complete: bool
    missing_values: List[int] = field(default_factory=list)
    
    @property
    def count(self) -> int:
        """Get count of numbers in sequence."""
        return len(self.numbers)
    
    @property
    def expected_count(self) -> int:
        """Get expected count based on range."""
        return self.end_value - self.start_value + 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "numbers": [n.to_dict() for n in self.numbers],
            "start_value": self.start_value,
            "end_value": self.end_value,
            "is_complete": self.is_complete,
            "missing_values": self.missing,
            "count": self.count,
            "expected_count": self.expected_count,
        }

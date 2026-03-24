"""
Pairing Models

Data models for postcard pairing.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np

from src.core.session import ImageResult, PostcardPair


@dataclass
class PairMatch:
    """Represents a potential pair match between front and back."""
    front_idx: int
    back_idx: int
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    
    # Individual scores
    spatial_score: float = 0.0
    size_score: float = 0.0
    color_score: float = 0.0
    texture_score: float = 0.0
    edge_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "front_idx": self.front_idx,
            "back_idx": self.back_idx,
            "confidence": self.confidence,
            "scores": self.scores,
            "spatial_score": self.spatial_score,
            "size_score": self.size_score,
            "color_score": self.color_score,
            "texture_score": self.texture_score,
            "edge_score": self.edge_score,
        }


@dataclass
class PairingResult:
    """Result of pairing operation."""
    pairs: List[PostcardPair] = field(default_factory=list)
    unmatched_fronts: List[int] = field(default_factory=list)
    unmatched_backs: List[int] = field(default_factory=list)
    match_matrix: Optional[np.ndarray] = None
    total_fronts: int = 0
    total_backs: int = 0
    
    @property
    def pair_count(self) -> int:
        """Get number of pairs."""
        return len(self.pairs)
    
    @property
    def match_rate(self) -> float:
        """Get match rate as percentage."""
        total = self.total_fronts + self.total_backs
        if total == 0:
            return 0.0
        matched = (self.pair_count * 2)
        return (matched / total) * 100
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "pairs": [p.to_dict() for p in self.pairs],
            "unmatched_fronts": self.unmatched_fronts,
            "unmatched_backs": self.unmatched_backs,
            "total_fronts": self.total_fronts,
            "total_backs": self.total_backs,
            "pair_count": self.pair_count,
            "match_rate": self.match_rate,
        }


@dataclass
class ImageFeatures:
    """Features extracted from an image for pairing."""
    idx: int
    path: str
    is_front: bool
    
    # Spatial features
    center_x: float = 0.0
    center_y: float = 0.0
    width: float = 0.0
    height: float = 0.0
    area: float = 0.0
    
    # Visual features
    color_histogram: Optional[np.ndarray] = None
    texture_features: Optional[np.ndarray] = None
    edge_features: Optional[np.ndarray] = None
    
    # Detection info
    confidence: float = 1.0
    rotation_angle: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (without numpy arrays)."""
        return {
            "idx": self.idx,
            "path": self.path,
            "is_front": self.is_front,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "width": self.width,
            "height": self.height,
            "area": self.area,
            "confidence": self.confidence,
            "rotation_angle": self.rotation_angle,
        }

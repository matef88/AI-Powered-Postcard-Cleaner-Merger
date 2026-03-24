"""
Pairing Scorer

Calculates similarity scores between front and back postcard images
for intelligent pairing.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from loguru import logger

from src.core.config import Config
from src.pairing.models import ImageFeatures


class PairingScorer:
    """
    Calculates pairing scores between front and back images.
    
    Uses multiple features to determine the best pairing:
    - Spatial proximity (images from same scan are often adjacent)
    - Size similarity (front/back of same postcard have similar size)
    - Color histogram correlation
    - Texture similarity
    - Edge features
    """
    
    def __init__(self, config: Config):
        """
        Initialize pairing scorer.
        
        Args:
            config: Application configuration
        """
        self.config = config
        
        # Weight configuration
        self.weights = {
            "spatial": config.get("pairing.spatial_weight", 0.3),
            "size": config.get("pairing.size_weight", 0.2),
            "color": config.get("pairing.color_weight", 0.2),
            "texture": config.get("pairing.texture_weight", 0.15),
            "edge": config.get("pairing.edge_weight", 0.15),
        }
        
        # Thresholds
        self.min_confidence = config.get("pairing.min_confidence", 0.5)
        self.max_spatial_distance = config.get("pairing.max_spatial_distance", 500)
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}

    def calculate_score(
        self,
        front: ImageFeatures,
        back: ImageFeatures,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate overall pairing score between front and back.
        
        Args:
            front: Front image features
            back: Back image features
            
        Returns:
            Tuple of (overall_score, individual_scores)
        """
        scores = {}
        
        # Calculate individual scores
        scores["spatial"] = self._spatial_score(front, back)
        scores["size"] = self._size_score(front, back)
        scores["color"] = self._color_score(front, back)
        scores["texture"] = self._texture_score(front, back)
        scores["edge"] = self._edge_score(front, back)
        
        # Calculate weighted average
        overall_score = sum(
            scores[key] * self.weights[key]
            for key in self.weights
        )
        
        return overall_score, scores

    def _spatial_score(
        self,
        front: ImageFeatures,
        back: ImageFeatures,
    ) -> float:
        """
        Calculate spatial proximity score.
        
        Images from the same postcard are typically scanned together
        and appear close to each other.
        
        Args:
            front: Front image features
            back: Back image features
            
        Returns:
            Score between 0 and 1
        """
        # Calculate center distance
        dx = front.center_x - back.center_x
        dy = front.center_y - back.center_y
        distance = np.sqrt(dx * dx + dy * dy)
        
        # Convert to score (closer = higher score)
        if distance >= self.max_spatial_distance:
            return 0.0
        
        score = 1.0 - (distance / self.max_spatial_distance)
        return max(0.0, min(1.0, score))

    def _size_score(
        self,
        front: ImageFeatures,
        back: ImageFeatures,
    ) -> float:
        """
        Calculate size similarity score.
        
        Front and back of the same postcard should have similar dimensions.
        
        Args:
            front: Front image features
            back: Back image features
            
        Returns:
            Score between 0 and 1
        """
        # Compare areas
        if front.area <= 0 or back.area <= 0:
            return 0.0
        
        area_ratio = min(front.area, back.area) / max(front.area, back.area)
        
        # Compare aspect ratios
        if front.width > 0 and front.height > 0:
            front_aspect = front.width / front.height
        else:
            front_aspect = 1.0
            
        if back.width > 0 and back.height > 0:
            back_aspect = back.width / back.height
        else:
            back_aspect = 1.0
        
        aspect_ratio = min(front_aspect, back_aspect) / max(front_aspect, back_aspect)
        
        # Combine scores
        score = (area_ratio * 0.6) + (aspect_ratio * 0.4)
        return max(0.0, min(1.0, score))

    def _color_score(
        self,
        front: ImageFeatures,
        back: ImageFeatures,
    ) -> float:
        """
        Calculate color histogram similarity score.
        
        Args:
            front: Front image features
            back: Back image features
            
        Returns:
            Score between 0 and 1
        """
        if front.color_histogram is None or back.color_histogram is None:
            return 0.5  # Neutral score if no data
        
        try:
            # Calculate histogram correlation
            correlation = cv2.compareHist(
                front.color_histogram,
                back.color_histogram,
                cv2.HISTCMP_CORREL,
            )
            
            # Normalize to 0-1 range (correlation is -1 to 1)
            score = (correlation + 1.0) / 2.0
            return max(0.0, min(1.0, score))
            
        except Exception as e:
            logger.debug(f"Color comparison failed: {e}")
            return 0.5

    def _texture_score(
        self,
        front: ImageFeatures,
        back: ImageFeatures,
    ) -> float:
        """
        Calculate texture similarity score.
        
        Args:
            front: Front image features
            back: Back image features
            
        Returns:
            Score between 0 and 1
        """
        if front.texture_features is None or back.texture_features is None:
            return 0.5  # Neutral score if no data
        
        try:
            # Calculate cosine similarity
            f1 = front.texture_features.flatten()
            f2 = back.texture_features.flatten()
            
            dot_product = np.dot(f1, f2)
            norm1 = np.linalg.norm(f1)
            norm2 = np.linalg.norm(f2)
            
            if norm1 > 0 and norm2 > 0:
                similarity = dot_product / (norm1 * norm2)
            else:
                similarity = 0.0
            
            # Normalize to 0-1 range
            score = (similarity + 1.0) / 2.0
            return max(0.0, min(1.0, score))
            
        except Exception as e:
            logger.debug(f"Texture comparison failed: {e}")
            return 0.5

    def _edge_score(
        self,
        front: ImageFeatures,
        back: ImageFeatures,
    ) -> float:
        """
        Calculate edge feature similarity score.
        
        Args:
            front: Front image features
            back: Back image features
            
        Returns:
            Score between 0 and 1
        """
        if front.edge_features is None or back.edge_features is None:
            return 0.5  # Neutral score if no data
        
        try:
            # Calculate histogram intersection
            f1 = front.edge_features.flatten().astype(np.float32)
            f2 = back.edge_features.flatten().astype(np.float32)
            
            # Normalize histograms
            f1 = f1 / (f1.sum() + 1e-7)
            f2 = f2 / (f2.sum() + 1e-7)
            
            # Intersection
            intersection = np.minimum(f1, f2).sum()
            
            return float(intersection)
            
        except Exception as e:
            logger.debug(f"Edge comparison failed: {e}")
            return 0.5

    def build_score_matrix(
        self,
        fronts: list[ImageFeatures],
        backs: list[ImageFeatures],
    ) -> np.ndarray:
        """
        Build a score matrix for all front/back combinations.
        
        Args:
            fronts: List of front image features
            backs: List of back image features
            
        Returns:
            Score matrix of shape (num_fronts, num_backs)
        """
        num_fronts = len(fronts)
        num_backs = len(backs)
        
        matrix = np.zeros((num_fronts, num_backs), dtype=np.float32)
        
        for i, front in enumerate(fronts):
            for j, back in enumerate(backs):
                score, _ = self.calculate_score(front, back)
                matrix[i, j] = score
        
        return matrix


# Import cv2 for histogram comparison
try:
    import cv2
except ImportError:
    cv2 = None

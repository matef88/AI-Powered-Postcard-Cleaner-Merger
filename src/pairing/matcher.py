"""
Postcard Matcher

Intelligent front/back postcard pairing using Hungarian algorithm.
"""

import numpy as np
from typing import List, Optional, Tuple
from scipy.optimize import linear_sum_assignment
from loguru import logger

from src.core.config import Config
from src.core.session import ImageResult, PostcardPair
from src.pairing.models import ImageFeatures, PairMatch, PairingResult
from src.pairing.scorer import PairingScorer


class PostcardMatcher:
    """
    Stage 2: Postcard Pairing
    
    Intelligently pairs front and back postcard images using
    computer vision features and the Hungarian matching algorithm.
    
    Algorithm:
    1. Extract features from all detected postcards
    2. Build score matrix for all front/back combinations
    3. Apply Hungarian algorithm for optimal assignment
    4. Filter matches by confidence threshold
    """
    
    def __init__(self, config: Config):
        """
        Initialize postcard matcher.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.scorer = PairingScorer(config)
        
        # Configuration
        self.min_confidence = config.get("pairing.min_confidence", 0.5)
        self.max_distance = config.get("pairing.max_spatial_distance", 500)

    def pair(
        self,
        image_results: List[ImageResult],
    ) -> PairingResult:
        """
        Pair front and back postcards from detection results.
        
        Args:
            image_results: List of image detection results
            
        Returns:
            PairingResult with paired and unmatched postcards
        """
        logger.info(f"Pairing {len(image_results)} image results")
        
        # Separate fronts and backs
        fronts = []
        backs = []
        
        for idx, result in enumerate(image_results):
            for det in result.detections:
                is_front = det.attributes.get("is_front", True)
                
                features = self._extract_features(idx, result, det)
                
                if is_front:
                    fronts.append(features)
                else:
                    backs.append(features)
        
        logger.info(f"Found {len(fronts)} fronts and {len(backs)} backs")
        
        # Build score matrix
        if fronts and backs:
            score_matrix = self.scorer.build_score_matrix(fronts, backs)
        else:
            score_matrix = np.array([])
        
        # Apply Hungarian algorithm
        matches = self._hungarian_matching(fronts, backs, score_matrix)
        
        # Build result
        result = PairingResult(
            total_fronts=len(fronts),
            total_backs=len(backs),
            match_matrix=score_matrix,
        )
        
        # Track matched indices
        matched_fronts = set()
        matched_backs = set()
        
        for match in matches:
            if match.confidence >= self.min_confidence:
                front_features = fronts[match.front_idx]
                back_features = backs[match.back_idx]
                
                # Create PostcardPair
                pair = PostcardPair(
                    front=image_results[front_features.idx] if front_features.idx < len(image_results) else None,
                    back=image_results[back_features.idx] if back_features.idx < len(image_results) else None,
                    pair_confidence=match.confidence,
                    status="pending",
                )
                
                result.pairs.append(pair)
                matched_fronts.add(match.front_idx)
                matched_backs.add(match.back_idx)
        
        # Track unmatched
        result.unmatched_fronts = [
            i for i in range(len(fronts)) if i not in matched_fronts
        ]
        result.unmatched_backs = [
            i for i in range(len(backs)) if i not in matched_backs
        ]
        
        logger.info(
            f"Pairing complete: {len(result.pairs)} pairs, "
            f"{len(result.unmatched_fronts)} unmatched fronts, "
            f"{len(result.unmatched_backs)} unmatched backs"
        )
        
        return result

    def _extract_features(
        self,
        idx: int,
        result: ImageResult,
        detection,
    ) -> ImageFeatures:
        """
        Extract features from a detection for pairing.
        
        Args:
            idx: Image index
            result: Image result
            detection: Detection object
            
        Returns:
            ImageFeatures object
        """
        bbox = detection.bbox
        is_front = detection.attributes.get("is_front", True)
        
        features = ImageFeatures(
            idx=idx,
            path=result.path,
            is_front=is_front,
            center_x=bbox.x + bbox.width / 2,
            center_y=bbox.y + bbox.height / 2,
            width=bbox.width,
            height=bbox.height,
            area=bbox.width * bbox.height,
            confidence=bbox.confidence,
            rotation_angle=bbox.angle,
        )
        
        return features

    def _hungarian_matching(
        self,
        fronts: List[ImageFeatures],
        backs: List[ImageFeatures],
        score_matrix: np.ndarray,
    ) -> List[PairMatch]:
        """
        Apply Hungarian algorithm for optimal matching.
        
        Args:
            fronts: List of front features
            backs: List of back features
            score_matrix: Score matrix (higher = better match)
            
        Returns:
            List of PairMatch objects
        """
        if len(fronts) == 0 or len(backs) == 0:
            return []
        
        # Hungarian algorithm minimizes cost, so we use (1 - score)
        cost_matrix = 1.0 - score_matrix
        
        # Solve assignment problem
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matches = []
        
        for row_idx, col_idx in zip(row_indices, col_indices):
            score = score_matrix[row_idx, col_idx]
            
            # Get individual scores
            _, individual_scores = self.scorer.calculate_score(
                fronts[row_idx],
                backs[col_idx],
            )
            
            match = PairMatch(
                front_idx=row_idx,
                back_idx=col_idx,
                confidence=float(score),
                scores=individual_scores,
                spatial_score=individual_scores.get("spatial", 0.0),
                size_score=individual_scores.get("size", 0.0),
                color_score=individual_scores.get("color", 0.0),
                texture_score=individual_scores.get("texture", 0.0),
                edge_score=individual_scores.get("edge", 0.0),
            )
            
            matches.append(match)
        
        # Sort by confidence (descending)
        matches.sort(key=lambda m: m.confidence, reverse=True)
        
        return matches

    def pair_from_paths(
        self,
        front_paths: List[str],
        back_paths: List[str],
    ) -> PairingResult:
        """
        Pair front and back images from file paths.
        
        This is a simplified pairing that uses only file names
        and ordering for matching.
        
        Args:
            front_paths: List of front image paths
            back_paths: List of back image paths
            
        Returns:
            PairingResult with paired postcards
        """
        logger.info(
            f"Simple pairing: {len(front_paths)} fronts, {len(back_paths)} backs"
        )
        
        result = PairingResult(
            total_fronts=len(front_paths),
            total_backs=len(back_paths),
        )
        
        # Simple sequential pairing
        num_pairs = min(len(front_paths), len(back_paths))
        
        for i in range(num_pairs):
            front_result = ImageResult(path=front_paths[i], processed=True)
            back_result = ImageResult(path=back_paths[i], processed=True)
            
            pair = PostcardPair(
                front=front_result,
                back=back_result,
                pair_id=i,
                pair_confidence=0.8,  # Default confidence for sequential pairing
                status="pending",
            )
            
            result.pairs.append(pair)
        
        # Track unmatched
        result.unmatched_fronts = list(range(num_pairs, len(front_paths)))
        result.unmatched_backs = list(range(num_pairs, len(back_paths)))
        
        return result

    def __repr__(self) -> str:
        """String representation."""
        return f"PostcardMatcher(min_confidence={self.min_confidence})"

"""
Postcard Extractor

Extracts, deskews, and processes individual postcards from scanner images.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
from loguru import logger

from src.core.config import Config
from src.core.session import BoundingBox
from src.utils.image_utils import read_image_unicode, save_image_unicode


class PostcardExtractor:
    """
    Stage 3: Postcard Extraction
    
    Extracts individual postcards from scanner images using detected
    bounding boxes, applies perspective correction and deskewing.
    
    Features:
    - Perspective transform using corner points
    - Automatic rotation correction
    - Image enhancement
    - Unicode path support
    """
    
    def __init__(self, config: Config):
        """
        Initialize postcard extractor.
        
        Args:
            config: Application configuration
        """
        self.config = config
        
        # Configuration
        self.output_dpi = config.get("formatting.output_dpi", 300)
        self.enhance_colors = config.get("formatting.enhance_colors", True)
        self.sharpen_output = config.get("formatting.sharpen_output", True)

    def extract(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        corners: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Extract postcard from image using bounding box.
        
        Args:
            image: Source image
            bbox: Bounding box with rotation
            corners: Optional corner points for perspective transform
            
        Returns:
            Extracted and deskewed postcard image
        """
        import cv2
        
        if corners is not None:
            # Use perspective transform with corners
            return self._perspective_extract(image, corners)
        else:
            # Use rotated rectangle extraction
            return self._rotated_extract(image, bbox)

    def _perspective_extract(
        self,
        image: np.ndarray,
        corners: np.ndarray,
    ) -> np.ndarray:
        """
        Extract using perspective transform.
        
        Args:
            image: Source image
            corners: 4 corner points (4, 2)
            
        Returns:
            Extracted image
        """
        import cv2
        
        # Order corners: top-left, top-right, bottom-right, bottom-left
        ordered_corners = self._order_corners(corners)
        
        # Calculate output dimensions
        width = int(max(
            np.linalg.norm(ordered_corners[0] - ordered_corners[1]),
            np.linalg.norm(ordered_corners[2] - ordered_corners[3]),
        ))
        height = int(max(
            np.linalg.norm(ordered_corners[0] - ordered_corners[3]),
            np.linalg.norm(ordered_corners[1] - ordered_corners[2]),
        ))
        
        # Destination points
        dst_points = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ], dtype=np.float32)
        
        # Calculate perspective matrix
        matrix = cv2.getPerspectiveTransform(
            ordered_corners.astype(np.float32),
            dst_points,
        )
        
        # Apply transform
        extracted = cv2.warpPerspective(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        
        return extracted

    def _rotated_extract(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
    ) -> np.ndarray:
        """
        Extract using rotated rectangle.
        
        Args:
            image: Source image
            bbox: Oriented bounding box
            
        Returns:
            Extracted and rotated image
        """
        import cv2
        
        # Calculate center and size
        center = (bbox.x + bbox.width / 2, bbox.y + bbox.height / 2)
        size = (bbox.width, bbox.height)
        angle = bbox.angle
        
        # Get rotation matrix
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Apply rotation
        rotated = cv2.warpAffine(
            image,
            matrix,
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        
        # Extract bounding rectangle
        x = int(center[0] - size[0] / 2)
        y = int(center[1] - size[1] / 2)
        w = int(size[0])
        h = int(size[1])
        
        # Clip to image bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, image.shape[1] - x)
        h = min(h, image.shape[0] - y)
        
        extracted = rotated[y:y+h, x:x+w]
        
        return extracted

    def _order_corners(self, corners: np.ndarray) -> np.ndarray:
        """
        Order corners in consistent order.
        
        Args:
            corners: Unordered corner points
            
        Returns:
            Ordered corners (TL, TR, BR, BL)
        """
        # Calculate center
        center = corners.mean(axis=0)
        
        # Sort by angle from center
        angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
        sorted_indices = np.argsort(angles)
        
        # Reorder to TL, TR, BR, BL
        ordered = corners[sorted_indices]
        
        # Ensure TL is first (smallest x + y)
        sums = ordered[:, 0] + ordered[:, 1]
        tl_idx = np.argmin(sums)
        
        # Rotate to start with TL
        ordered = np.roll(ordered, -tl_idx, axis=0)
        
        return ordered

    def deskew(
        self,
        image: np.ndarray,
        max_angle: float = 45.0,
    ) -> Tuple[np.ndarray, float]:
        """
        Deskew an image using Hough line detection.
        
        Args:
            image: Input image
            max_angle: Maximum rotation angle to correct
            
        Returns:
            Tuple of (deskewed_image, detected_angle)
        """
        import cv2
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Hough line detection
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=100,
            minLineLength=100,
            maxLineGap=10,
        )
        
        if lines is None:
            return image, 0.0
        
        # Calculate angles
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)
        
        # Find dominant angle
        angles = np.array(angles)
        
        # Filter angles near horizontal
        horizontal_angles = angles[np.abs(angles) < max_angle]
        
        if len(horizontal_angles) == 0:
            return image, 0.0
        
        median_angle = np.median(horizontal_angles)
        
        # Correct rotation
        if abs(median_angle) > 0.5:  # Only correct if significant
            height, width = image.shape[:2]
            center = (width // 2, height // 2)
            
            matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
            
            # Calculate new size to avoid clipping
            cos = np.abs(matrix[0, 0])
            sin = np.abs(matrix[0, 1])
            new_width = int(height * sin + width * cos)
            new_height = int(height * cos + width * sin)
            
            # Adjust matrix for new size
            matrix[0, 2] += (new_width - width) / 2
            matrix[1, 2] += (new_height - height) / 2
            
            rotated = cv2.warpAffine(
                image,
                matrix,
                (new_width, new_height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            
            return rotated, median_angle
        
        return image, 0.0

    def enhance(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Apply image enhancement.
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        import cv2
        
        result = image.copy()
        
        # Color enhancement
        if self.enhance_colors and len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge and convert back
            lab = cv2.merge([l, a, b])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Sharpening
        if self.sharpen_output:
            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0],
            ])
            result = cv2.filter2D(result, -1, kernel)
        
        return result

    def extract_from_path(
        self,
        image_path: str,
        bbox: BoundingBox,
        corners: Optional[np.ndarray] = None,
        output_path: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Extract postcard from image file.
        
        Args:
            image_path: Path to source image
            bbox: Bounding box
            corners: Optional corner points
            output_path: Optional path to save result
            
        Returns:
            Extracted image or None if failed
        """
        # Read image
        image = read_image_unicode(image_path)
        
        if image is None:
            logger.error(f"Failed to read image: {image_path}")
            return None
        
        # Extract
        extracted = self.extract(image, bbox, corners)
        
        # Deskew
        extracted, _ = self.deskew(extracted)
        
        # Enhance
        extracted = self.enhance(extracted)
        
        # Save if output path provided
        if output_path:
            if save_image_unicode(output_path, extracted):
                logger.debug(f"Saved extracted image: {output_path}")
            else:
                logger.warning(f"Failed to save extracted image: {output_path}")
        
        return extracted

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"PostcardExtractor("
            f"dpi={self.output_dpi}, "
            f"enhance={self.enhance_colors})"
        )

"""
Mask generation utilities for inpainting.
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2


class MaskGenerator:
    """
    Generate inpainting masks from various inputs.

    Supports:
    - Bounding box regions
    - Polygon regions
    - Connected components
    """

    def __init__(
        self,
        dilation: int = 5,
        blur: int = 0,
    ):
        """
        Initialize mask generator.

        Args:
            dilation: Pixels to dilate mask
            blur: Gaussian blur kernel size (0 = no blur)
        """
        self.dilation = dilation
        self.blur = blur

    def generate(
        self,
        image_shape: Tuple[int, int],
        regions: List[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        """
        Generate mask from bounding box regions.

        Args:
            image_shape: (height, width)
            regions: List of (x, y, w, h) bounding boxes

        Returns:
            Binary mask (255 = inpaint, 0 = keep)
        """
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)

        for x, y, rw, rh in regions:
            # Ensure valid bounds
            x = max(0, x)
            y = max(0, y)
            x2 = min(w, x + rw)
            y2 = min(h, y + rh)

            mask[y:y2, x:x2] = 255

        # Apply dilation
        if self.dilation > 0:
            kernel = np.ones(
                (self.dilation * 2 + 1, self.dilation * 2 + 1),
                np.uint8
            )
            mask = cv2.dilate(mask, kernel, iterations=1)

        # Apply blur for smooth edges
        if self.blur > 0:
            mask = cv2.GaussianBlur(mask, (self.blur * 2 + 1, self.blur * 2 + 1), 0)

        return mask

    def generate_from_polygons(
        self,
        image_shape: Tuple[int, int],
        polygons: List[np.ndarray],
    ) -> np.ndarray:
        """
        Generate mask from polygon regions.

        Args:
            image_shape: (height, width)
            polygons: List of polygon point arrays (N, 2)

        Returns:
            Binary mask
        """
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)

        for polygon in polygons:
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)

        # Apply dilation
        if self.dilation > 0:
            kernel = np.ones(
                (self.dilation * 2 + 1, self.dilation * 2 + 1),
                np.uint8
            )
            mask = cv2.dilate(mask, kernel, iterations=1)

        # Apply blur
        if self.blur > 0:
            mask = cv2.GaussianBlur(mask, (self.blur * 2 + 1, self.blur * 2 + 1), 0)

        return mask

    def generate_from_points(
        self,
        image_shape: Tuple[int, int],
        points: np.ndarray,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Generate mask from point annotations.

        Args:
            image_shape: (height, width)
            points: Point coordinates (N, 2)
            threshold: Confidence threshold

        Returns:
            Binary mask
        """
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)

        # Draw points as small circles
        for x, y in points:
            cv2.circle(mask, (int(x), int(y)), 3, 255, -1)

        # Dilate to connect nearby points
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2)

        return mask

    def refine_mask(
        self,
        mask: np.ndarray,
        image: Optional[np.ndarray] = None,
        use_edge_detection: bool = True,
    ) -> np.ndarray:
        """
        Refine mask boundaries.

        Args:
            mask: Input mask
            image: Optional image for edge-aware refinement
            use_edge_detection: Use edge detection for refinement

        Returns:
            Refined mask
        """
        refined = mask.copy()

        # Morphological opening to remove noise
        kernel = np.ones((3, 3), np.uint8)
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel)

        # Edge-aware refinement
        if image is not None and use_edge_detection:
            # Detect edges in image
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)

            # Dilate edges
            edges_dilated = cv2.dilate(edges, kernel, iterations=1)

            # Don't inpaint across strong edges
            refined = cv2.bitwise_and(refined, cv2.bitwise_not(edges_dilated))

        return refined

    def combine_masks(
        self,
        masks: List[np.ndarray],
        operation: str = "union",
    ) -> np.ndarray:
        """
        Combine multiple masks.

        Args:
            masks: List of masks
            operation: "union", "intersection", or "difference"

        Returns:
            Combined mask
        """
        if not masks:
            return np.zeros((100, 100), dtype=np.uint8)

        result = masks[0].copy()

        for mask in masks[1:]:
            if operation == "union":
                result = np.maximum(result, mask)
            elif operation == "intersection":
                result = np.minimum(result, mask)
            elif operation == "difference":
                result = cv2.bitwise_and(result, cv2.bitwise_not(mask))

        return result

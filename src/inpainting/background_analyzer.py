"""
Background complexity analysis for inpainting method selection.
"""

from typing import Tuple
import numpy as np
import cv2
from loguru import logger


class BackgroundAnalyzer:
    """
    Analyze background complexity to select optimal inpainting method.

    Simple backgrounds (solid colors, smooth gradients) can use fast
    OpenCV inpainting. Complex backgrounds (textures, patterns) benefit
    from AI-based methods like LaMa.
    """

    def __init__(
        self,
        edge_threshold: float = 0.1,
        texture_threshold: float = 0.15,
        gradient_threshold: float = 0.2,
    ):
        """
        Initialize analyzer.

        Args:
            edge_threshold: Threshold for edge density
            texture_threshold: Threshold for texture variance
            gradient_threshold: Threshold for gradient magnitude
        """
        self.edge_threshold = edge_threshold
        self.texture_threshold = texture_threshold
        self.gradient_threshold = gradient_threshold

    def analyze(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> float:
        """
        Analyze background complexity around masked region.

        Args:
            image: Input image (BGR)
            mask: Binary mask (255 = inpaint region)

        Returns:
            Complexity score (0.0 = simple, 1.0 = complex)
        """
        # Expand mask to analyze surrounding area
        kernel = np.ones((50, 50), np.uint8)
        expanded_mask = cv2.dilate(mask, kernel, iterations=1)

        # Get region of interest (surrounding area)
        roi_mask = expanded_mask - (mask > 0).astype(np.uint8) * 255

        if roi_mask.sum() == 0:
            # No surrounding area, assume medium complexity
            return 0.5

        # Extract ROI pixels
        roi_pixels = image[roi_mask > 0]

        if len(roi_pixels) < 100:
            return 0.5

        # Calculate metrics
        edge_score = self._calculate_edge_density(image, roi_mask)
        texture_score = self._calculate_texture_variance(roi_pixels)
        gradient_score = self._calculate_gradient_magnitude(image, roi_mask)
        color_variance = self._calculate_color_variance(roi_pixels)

        # Combine scores
        complexity = (
            edge_score * 0.3 +
            texture_score * 0.3 +
            gradient_score * 0.2 +
            color_variance * 0.2
        )

        return min(1.0, complexity)

    def _calculate_edge_density(
        self,
        image: np.ndarray,
        roi_mask: np.ndarray,
    ) -> float:
        """Calculate edge density in ROI."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detect edges
        edges = cv2.Canny(gray, 50, 150)

        # Calculate density in ROI
        roi_edges = edges[roi_mask > 0]
        if len(roi_edges) == 0:
            return 0.0

        edge_density = np.sum(roi_edges > 0) / len(roi_edges)

        # Normalize
        return min(1.0, edge_density / self.edge_threshold)

    def _calculate_texture_variance(self, pixels: np.ndarray) -> float:
        """Calculate texture variance in ROI pixels."""
        if len(pixels) < 10:
            return 0.0

        # Calculate variance for each channel
        variances = np.var(pixels.astype(np.float32), axis=0)
        avg_variance = np.mean(variances)

        # Normalize (assuming max variance of ~10000 for 8-bit images)
        normalized = avg_variance / 10000.0

        return min(1.0, normalized / self.texture_threshold)

    def _calculate_gradient_magnitude(
        self,
        image: np.ndarray,
        roi_mask: np.ndarray,
    ) -> float:
        """Calculate average gradient magnitude in ROI."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Calculate gradients
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        # Calculate magnitude
        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # Average in ROI
        roi_magnitude = magnitude[roi_mask > 0]
        if len(roi_magnitude) == 0:
            return 0.0

        avg_magnitude = np.mean(roi_magnitude)

        # Normalize (max magnitude is ~360 for 8-bit)
        normalized = avg_magnitude / 360.0

        return min(1.0, normalized / self.gradient_threshold)

    def _calculate_color_variance(self, pixels: np.ndarray) -> float:
        """Calculate color distribution variance."""
        if len(pixels) < 10:
            return 0.0

        # Convert to float
        pixels_float = pixels.astype(np.float32)

        # Calculate mean color
        mean_color = np.mean(pixels_float, axis=0)

        # Calculate average distance from mean
        distances = np.sqrt(np.sum((pixels_float - mean_color) ** 2, axis=1))
        avg_distance = np.mean(distances)

        # Normalize (max distance is ~441 for RGB)
        normalized = avg_distance / 441.0

        return min(1.0, normalized * 2)  # Scale up for sensitivity

    def get_dominant_color(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[int, int, int]:
        """
        Get dominant background color.

        Args:
            image: Input image
            mask: Binary mask

        Returns:
            Dominant BGR color
        """
        # Expand mask to get surrounding area
        kernel = np.ones((30, 30), np.uint8)
        expanded_mask = cv2.dilate(mask, kernel, iterations=1)
        roi_mask = expanded_mask - (mask > 0).astype(np.uint8) * 255

        if roi_mask.sum() == 0:
            return (255, 255, 255)  # Default white

        # Get ROI pixels
        roi_pixels = image[roi_mask > 0]

        if len(roi_pixels) == 0:
            return (255, 255, 255)

        # Calculate mean color
        mean_color = np.mean(roi_pixels, axis=0).astype(int)

        return tuple(mean_color)

    def is_uniform_background(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        threshold: float = 0.1,
    ) -> bool:
        """
        Check if background is relatively uniform.

        Args:
            image: Input image
            mask: Binary mask
            threshold: Variance threshold

        Returns:
            True if background is uniform
        """
        complexity = self.analyze(image, mask)
        return complexity < threshold

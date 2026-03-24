"""
Image Merger

Merges front and back postcard images with configurable layouts.
"""

import numpy as np
from typing import Optional, Tuple, List
from loguru import logger

from src.core.config import Config
from src.formatting.margins import MarginConfig, MarginStyle


class ImageMerger:
    """
    Merges postcard images with configurable layouts and margins.
    
    Supports multiple merge modes:
    - Side-by-side: Front | Back
    - Top-bottom: Front / Back
    - Single with margins
    """
    
    def __init__(self, config: Config):
        """
        Initialize image merger.
        
        Args:
            config: Application configuration
        """
        self.config = config
        
        # Default margin configuration
        self.default_margin = MarginConfig.from_style(MarginStyle.SOLID_WHITE)

    def merge_side_by_side(
        self,
        front: np.ndarray,
        back: np.ndarray,
        margin_config: Optional[MarginConfig] = None,
        spacing: int = 20,
    ) -> np.ndarray:
        """
        Merge front and back images side by side.
        
        Args:
            front: Front image
            back: Back image
            margin_config: Margin configuration
            spacing: Space between images
            
        Returns:
            Merged image
        """
        import cv2
        
        margin = margin_config or self.default_margin
        
        # Resize to same height
        target_height = max(front.shape[0], back.shape[0])
        
        if front.shape[0] != target_height:
            scale = target_height / front.shape[0]
            new_width = int(front.shape[1] * scale)
            front = cv2.resize(front, (new_width, target_height))
        
        if back.shape[0] != target_height:
            scale = target_height / back.shape[0]
            new_width = int(back.shape[1] * scale)
            back = cv2.resize(back, (new_width, target_height))
        
        # Calculate output size
        total_width = (
            margin.left +
            front.shape[1] +
            spacing +
            back.shape[1] +
            margin.right
        )
        total_height = target_height + margin.top + margin.bottom
        
        # Create canvas
        canvas = self._create_canvas(
            (total_width, total_height),
            margin,
        )
        
        # Place images
        y_offset = margin.top
        x_offset = margin.left
        
        canvas[
            y_offset:y_offset + front.shape[0],
            x_offset:x_offset + front.shape[1]
        ] = front
        
        x_offset += front.shape[1] + spacing
        
        canvas[
            y_offset:y_offset + back.shape[0],
            x_offset:x_offset + back.shape[1]
        ] = back
        
        # Apply effects
        canvas = self._apply_effects(canvas, margin)
        
        return canvas

    def merge_top_bottom(
        self,
        front: np.ndarray,
        back: np.ndarray,
        margin_config: Optional[MarginConfig] = None,
        spacing: int = 20,
    ) -> np.ndarray:
        """
        Merge front and back images top to bottom.
        
        Args:
            front: Front image
            back: Back image
            margin_config: Margin configuration
            spacing: Space between images
            
        Returns:
            Merged image
        """
        import cv2
        
        margin = margin_config or self.default_margin
        
        # Resize to same width
        target_width = max(front.shape[1], back.shape[1])
        
        if front.shape[1] != target_width:
            scale = target_width / front.shape[1]
            new_height = int(front.shape[0] * scale)
            front = cv2.resize(front, (target_width, new_height))
        
        if back.shape[1] != target_width:
            scale = target_width / back.shape[1]
            new_height = int(back.shape[0] * scale)
            back = cv2.resize(back, (target_width, new_height))
        
        # Calculate output size
        total_width = target_width + margin.left + margin.right
        total_height = (
            margin.top +
            front.shape[0] +
            spacing +
            back.shape[0] +
            margin.bottom
        )
        
        # Create canvas
        canvas = self._create_canvas(
            (total_width, total_height),
            margin,
        )
        
        # Place images
        x_offset = margin.left
        y_offset = margin.top
        
        canvas[
            y_offset:y_offset + front.shape[0],
            x_offset:x_offset + front.shape[1]
        ] = front
        
        y_offset += front.shape[0] + spacing
        
        canvas[
            y_offset:y_offset + back.shape[0],
            x_offset:x_offset + back.shape[1]
        ] = back
        
        # Apply effects
        canvas = self._apply_effects(canvas, margin)
        
        return canvas

    def add_margins(
        self,
        image: np.ndarray,
        margin_config: Optional[MarginConfig] = None,
    ) -> np.ndarray:
        """
        Add margins around a single image.
        
        Args:
            image: Input image
            margin_config: Margin configuration
            
        Returns:
            Image with margins
        """
        margin = margin_config or self.default_margin
        
        # Calculate output size
        output_size = margin.calculate_output_size(
            (image.shape[1], image.shape[0])
        )
        
        # Create canvas
        canvas = self._create_canvas(output_size, margin)
        
        # Place image
        x_offset = margin.left
        y_offset = margin.top
        
        # Handle case where image might be larger than canvas
        available_width = output_size[0] - margin.left - margin.right
        available_height = output_size[1] - margin.top - margin.bottom
        
        if available_width < image.shape[1] or available_height < image.shape[0]:
            # Center the image
            x_offset = (output_size[0] - image.shape[1]) // 2
            y_offset = (output_size[1] - image.shape[0]) // 2
        
        # Place image
        canvas[
            y_offset:y_offset + min(image.shape[0], output_size[1] - y_offset),
            x_offset:x_offset + min(image.shape[1], output_size[0] - x_offset)
        ] = image[
            :min(image.shape[0], output_size[1] - y_offset),
            :min(image.shape[1], output_size[0] - x_offset)
        ]
        
        # Apply effects
        canvas = self._apply_effects(canvas, margin)
        
        return canvas

    def _create_canvas(
        self,
        size: Tuple[int, int],
        margin: MarginConfig,
    ) -> np.ndarray:
        """
        Create canvas with background.
        
        Args:
            size: Canvas size (width, height)
            margin: Margin configuration
            
        Returns:
            Canvas array
        """
        import cv2
        
        width, height = size
        
        # Create solid color canvas
        canvas = np.full(
            (height, width, 3),
            margin.color,
            dtype=np.uint8,
        )
        
        # Apply gradient if enabled
        if margin.gradient_enabled:
            canvas = self._apply_gradient(canvas, margin)
        
        # Apply texture if enabled
        if margin.texture_enabled and margin.texture_path:
            canvas = self._apply_texture(canvas, margin)
        
        return canvas

    def _apply_gradient(
        self,
        canvas: np.ndarray,
        margin: MarginConfig,
    ) -> np.ndarray:
        """
        Apply gradient effect to canvas.
        
        Args:
            canvas: Canvas array
            margin: Margin configuration
            
        Returns:
            Canvas with gradient
        """
        import cv2
        
        height, width = canvas.shape[:2]
        
        # Create gradient mask
        if margin.gradient_direction == "radial":
            # Radial gradient from center
            y, x = np.ogrid[:height, :width]
            center_y, center_x = height // 2, width // 2
            distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            max_distance = np.sqrt(center_x**2 + center_y**2)
            mask = distance / max_distance
            
        elif margin.gradient_direction == "linear_horizontal":
            # Horizontal gradient
            mask = np.linspace(0, 1, width)
            mask = np.tile(mask, (height, 1))
            
        else:  # linear_vertical
            # Vertical gradient
            mask = np.linspace(0, 1, height)
            mask = np.tile(mask.reshape(-1, 1), (1, width))
        
        # Apply gradient
        gradient_color = np.array(margin.gradient_color, dtype=np.float32)
        base_color = np.array(margin.color, dtype=np.float32)
        
        mask = mask[:, :, np.newaxis]
        gradient = (base_color * (1 - mask) + gradient_color * mask).astype(np.uint8)
        
        return gradient

    def _apply_texture(
        self,
        canvas: np.ndarray,
        margin: MarginConfig,
    ) -> np.ndarray:
        """
        Apply texture overlay to canvas.
        
        Args:
            canvas: Canvas array
            margin: Margin configuration
            
        Returns:
            Canvas with texture
        """
        import cv2
        
        try:
            texture = cv2.imread(margin.texture_path)
            
            if texture is None:
                return canvas
            
            # Resize texture to canvas size
            texture = cv2.resize(texture, (canvas.shape[1], canvas.shape[0]))
            
            # Blend with opacity
            result = cv2.addWeighted(
                canvas,
                1 - margin.texture_opacity,
                texture,
                margin.texture_opacity,
                0,
            )
            
            return result
            
        except Exception as e:
            logger.debug(f"Failed to apply texture: {e}")
            return canvas

    def _apply_effects(
        self,
        canvas: np.ndarray,
        margin: MarginConfig,
    ) -> np.ndarray:
        """
        Apply post-processing effects.
        
        Args:
            canvas: Canvas array
            margin: Margin configuration
            
        Returns:
            Processed canvas
        """
        import cv2
        
        result = canvas.copy()
        
        # Apply vintage effect
        if margin.vintage_enabled:
            result = self._apply_vintage(result, margin)
        
        # Apply border
        if margin.border_enabled:
            result = self._apply_border(result, margin)
        
        return result

    def _apply_vintage(
        self,
        canvas: np.ndarray,
        margin: MarginConfig,
    ) -> np.ndarray:
        """
        Apply vintage effect.
        
        Args:
            canvas: Canvas array
            margin: Margin configuration
            
        Returns:
            Canvas with vintage effect
        """
        import cv2
        
        # Add slight sepia tone
        sepia_kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ])
        
        sepia = cv2.transform(canvas, sepia_kernel)
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        
        # Blend with original
        result = cv2.addWeighted(
            canvas,
            1 - margin.vintage_intensity,
            sepia,
            margin.vintage_intensity,
            0,
        )
        
        # Add vignette
        if margin.vignette_strength > 0:
            result = self._apply_vignette(result, margin.vignette_strength)
        
        return result

    def _apply_vignette(
        self,
        image: np.ndarray,
        strength: float,
    ) -> np.ndarray:
        """
        Apply vignette effect.
        
        Args:
            image: Input image
            strength: Vignette strength (0-1)
            
        Returns:
            Image with vignette
        """
        import cv2
        
        height, width = image.shape[:2]
        
        # Create vignette mask
        y, x = np.ogrid[:height, :width]
        center_y, center_x = height // 2, width // 2
        
        # Calculate distance from center
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_distance = np.sqrt(center_x**2 + center_y**2)
        
        # Create vignette
        vignette = 1 - (distance / max_distance) * strength
        vignette = np.clip(vignette, 0, 1)
        
        # Apply vignette
        result = image.copy()
        for i in range(3):
            result[:, :, i] = (result[:, :, i] * vignette).astype(np.uint8)
        
        return result

    def _apply_border(
        self,
        canvas: np.ndarray,
        margin: MarginConfig,
    ) -> np.ndarray:
        """
        Apply border around image.
        
        Args:
            canvas: Canvas array
            margin: Margin configuration
            
        Returns:
            Canvas with border
        """
        import cv2
        
        result = cv2.copyMakeBorder(
            canvas,
            margin.border_width,
            margin.border_width,
            margin.border_width,
            margin.border_width,
            cv2.BORDER_CONSTANT,
            value=margin.border_color,
        )
        
        return result

    def __repr__(self) -> str:
        """String representation."""
        return f"ImageMerger(default_style={self.default_margin.style.value})"

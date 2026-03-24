"""
Margin Configuration

Configuration and styles for postcard presentation margins.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple, Optional, Dict, Any
import numpy as np


class MarginStyle(Enum):
    """Available margin styles."""
    SOLID_WHITE = "solid_white"
    SOLID_BLACK = "solid_black"
    GRADIENT_WHITE = "gradient_white"
    GRADIENT_BLACK = "gradient_black"
    VINTAGE = "vintage"
    TEXTURED = "textured"
    CUSTOM = "custom"


@dataclass
class MarginConfig:
    """
    Configuration for postcard margins.
    
    Defines the appearance and dimensions of margins added
    around postcards for presentation.
    """
    style: MarginStyle = MarginStyle.SOLID_WHITE
    top: int = 50
    bottom: int = 50
    left: int = 50
    right: int = 50
    color: Tuple[int, int, int] = (255, 255, 255)  # BGR format
    opacity: float = 1.0
    
    # Gradient settings
    gradient_enabled: bool = False
    gradient_color: Tuple[int, int, int] = (240, 240, 240)
    gradient_direction: str = "radial"  # radial, linear_horizontal, linear_vertical
    
    # Texture settings
    texture_enabled: bool = False
    texture_path: Optional[str] = None
    texture_opacity: float = 0.3
    
    # Vintage effect settings
    vintage_enabled: bool = False
    vintage_intensity: float = 0.2
    vignette_strength: float = 0.3
    
    # Border settings
    border_enabled: bool = False
    border_width: int = 2
    border_color: Tuple[int, int, int] = (200, 200, 200)
    
    # Aspect ratio settings
    target_aspect_ratio: Optional[float] = None  # e.g., 4/3, 16/9, None for auto
    min_margin_percent: float = 0.05  # Minimum margin as % of image size

    @classmethod
    def from_style(cls, style: MarginStyle) -> "MarginConfig":
        """
        Create configuration from a predefined style.
        
        Args:
            style: Margin style enum value
            
        Returns:
            MarginConfig with style defaults
        """
        configs = {
            MarginStyle.SOLID_WHITE: cls(
                style=style,
                color=(255, 255, 255),
            ),
            MarginStyle.SOLID_BLACK: cls(
                style=style,
                color=(0, 0, 0),
            ),
            MarginStyle.GRADIENT_WHITE: cls(
                style=style,
                color=(255, 255, 255),
                gradient_enabled=True,
                gradient_color=(240, 240, 240),
            ),
            MarginStyle.GRADIENT_BLACK: cls(
                style=style,
                color=(30, 30, 30),
                gradient_enabled=True,
                gradient_color=(10, 10, 10),
            ),
            MarginStyle.VINTAGE: cls(
                style=style,
                color=(250, 245, 235),
                vintage_enabled=True,
                border_enabled=True,
                border_color=(180, 160, 140),
            ),
            MarginStyle.TEXTURED: cls(
                style=style,
                color=(255, 255, 255),
                texture_enabled=True,
                texture_opacity=0.2,
            ),
        }
        
        return configs.get(style, cls())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MarginConfig":
        """
        Create configuration from dictionary.
        
        Args:
            data: Dictionary with configuration values
            
        Returns:
            MarginConfig instance
        """
        style_str = data.get("style", "solid_white")
        try:
            style = MarginStyle(style_str)
        except ValueError:
            style = MarginStyle.SOLID_WHITE
        
        return cls(
            style=style,
            top=data.get("top", 50),
            bottom=data.get("bottom", 50),
            left=data.get("left", 50),
            right=data.get("right", 50),
            color=tuple(data.get("color", [255, 255, 255])),
            opacity=data.get("opacity", 1.0),
            gradient_enabled=data.get("gradient_enabled", False),
            gradient_color=tuple(data.get("gradient_color", [240, 240, 240])),
            gradient_direction=data.get("gradient_direction", "radial"),
            texture_enabled=data.get("texture_enabled", False),
            texture_path=data.get("texture_path"),
            texture_opacity=data.get("texture_opacity", 0.3),
            vintage_enabled=data.get("vintage_enabled", False),
            vintage_intensity=data.get("vintage_intensity", 0.2),
            vignette_strength=data.get("vignette_strength", 0.3),
            border_enabled=data.get("border_enabled", False),
            border_width=data.get("border_width", 2),
            border_color=tuple(data.get("border_color", [200, 200, 200])),
            target_aspect_ratio=data.get("target_aspect_ratio"),
            min_margin_percent=data.get("min_margin_percent", 0.05),
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "style": self.style.value,
            "top": self.top,
            "bottom": self.bottom,
            "left": self.left,
            "right": self.right,
            "color": list(self.color),
            "opacity": self.opacity,
            "gradient_enabled": self.gradient_enabled,
            "gradient_color": list(self.gradient_color),
            "gradient_direction": self.gradient_direction,
            "texture_enabled": self.texture_enabled,
            "texture_path": self.texture_path,
            "texture_opacity": self.texture_opacity,
            "vintage_enabled": self.vintage_enabled,
            "vintage_intensity": self.vintage_intensity,
            "vignette_strength": self.vignette_strength,
            "border_enabled": self.border_enabled,
            "border_width": self.border_width,
            "border_color": list(self.border_color),
            "target_aspect_ratio": self.target_aspect_ratio,
            "min_margin_percent": self.min_margin_percent,
        }

    def get_total_width(self) -> int:
        """Get total horizontal margin."""
        return self.left + self.right

    def get_total_height(self) -> int:
        """Get total vertical margin."""
        return self.top + self.bottom

    def calculate_output_size(
        self,
        image_size: Tuple[int, int],
    ) -> Tuple[int, int]:
        """
        Calculate output size with margins.
        
        Args:
            image_size: Original image size (width, height)
            
        Returns:
            Output size (width, height)
        """
        width, height = image_size
        
        # Apply target aspect ratio if specified
        if self.target_aspect_ratio:
            current_ratio = width / height
            
            if current_ratio > self.target_aspect_ratio:
                # Image is wider, add vertical padding
                target_height = int(width / self.target_aspect_ratio)
                extra_height = target_height - height
                top = max(self.top, extra_height // 2)
                bottom = max(self.bottom, extra_height - top)
            else:
                # Image is taller, add horizontal padding
                target_width = int(height * self.target_aspect_ratio)
                extra_width = target_width - width
                left = max(self.left, extra_width // 2)
                right = max(self.right, extra_width - left)
        else:
            top, bottom = self.top, self.bottom
            left, right = self.left, self.right
        
        output_width = width + left + right
        output_height = height + top + bottom
        
        return (output_width, output_height)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"MarginConfig(style={self.style.value}, "
            f"margins=({self.top}, {self.right}, {self.bottom}, {self.left}))"
        )

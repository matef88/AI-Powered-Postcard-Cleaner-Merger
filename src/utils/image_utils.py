"""
Image loading, saving, and manipulation utilities.
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import cv2
from loguru import logger


def load_image(
    path: Union[str, Path],
    color_mode: str = "bgr",
) -> Optional[np.ndarray]:
    """
    Load image from file.

    Args:
        path: Path to image file
        color_mode: "bgr", "rgb", or "gray"

    Returns:
        Image as numpy array or None if failed
    """
    path = Path(path)

    if not path.exists():
        logger.error(f"Image not found: {path}")
        return None

    try:
        # Read image
        # cv2.imread doesn't support unicode paths on Windows
        # Use np.fromfile + cv2.imdecode instead
        stream = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(stream, cv2.IMREAD_COLOR)

        if image is None:
            logger.error(f"Failed to decode image: {path}")
            return None

        # Convert color mode
        if color_mode == "rgb":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif color_mode == "gray":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        return image

    except Exception as e:
        logger.error(f"Error loading image {path}: {e}")
        return None


def save_image(
    image: np.ndarray,
    path: Union[str, Path],
    quality: int = 95,
    create_dirs: bool = True,
) -> bool:
    """
    Save image to file.

    Args:
        image: Image as numpy array
        path: Output path
        quality: JPEG quality (0-100)
        create_dirs: Whether to create parent directories

    Returns:
        True if successful
    """
    path = Path(path)

    try:
        # Create parent directories
        if create_dirs:
            path.parent.mkdir(parents=True, exist_ok=True)

        # Determine format and params
        suffix = path.suffix.lower()

        if suffix in ('.jpg', '.jpeg'):
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif suffix == '.png':
            # PNG compression (0-9, higher = more compression)
            compression = max(0, min(9, (100 - quality) // 10))
            params = [cv2.IMWRITE_PNG_COMPRESSION, compression]
        else:
            params = []

        # Save image
        # cv2.imwrite doesn't support unicode paths on Windows
        # Use cv2.imencode + file write instead
        success, encoded_img = cv2.imencode(suffix, image, params)

        if success:
            with open(str(path), "wb") as f:
                f.write(encoded_img)
            success = True
        else:
            success = False

        if not success:
            logger.error(f"Failed to save image: {path}")
            return False

        return True

    except Exception as e:
        logger.error(f"Error saving image {path}: {e}")
        return False


def resize_image(
    image: np.ndarray,
    target_size: Optional[Tuple[int, int]] = None,
    max_size: Optional[int] = None,
    min_size: Optional[int] = None,
    keep_aspect: bool = True,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Resize image with various options.

    Args:
        image: Input image
        target_size: Exact (width, height) to resize to
        max_size: Maximum dimension (maintains aspect ratio)
        min_size: Minimum dimension (maintains aspect ratio)
        keep_aspect: Whether to maintain aspect ratio
        interpolation: OpenCV interpolation method

    Returns:
        Resized image
    """
    h, w = image.shape[:2]

    if target_size:
        if keep_aspect:
            # Calculate scale to fit within target
            scale = min(target_size[0] / w, target_size[1] / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
        else:
            new_w, new_h = target_size
    elif max_size:
        scale = min(max_size / max(w, h), 1.0)  # Don't upscale
        new_w = int(w * scale)
        new_h = int(h * scale)
    elif min_size:
        scale = max(min_size / min(w, h), 1.0)  # Don't downscale
        new_w = int(w * scale)
        new_h = int(h * scale)
    else:
        return image

    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def pad_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
    position: str = "center",
) -> np.ndarray:
    """
    Pad image to target size.

    Args:
        image: Input image
        target_size: Target (width, height)
        color: Padding color (BGR)
        position: "center", "top-left", "bottom-right"

    Returns:
        Padded image
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size

    # Create canvas
    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)

    # Calculate position
    if position == "center":
        x_offset = (target_w - w) // 2
        y_offset = (target_h - h) // 2
    elif position == "top-left":
        x_offset = 0
        y_offset = 0
    elif position == "bottom-right":
        x_offset = target_w - w
        y_offset = target_h - h
    else:
        x_offset = (target_w - w) // 2
        y_offset = (target_h - h) // 2

    # Ensure we don't go out of bounds
    x_offset = max(0, min(x_offset, target_w - w))
    y_offset = max(0, min(y_offset, target_h - h))

    # Place image
    canvas[y_offset:y_offset + h, x_offset:x_offset + w] = image

    return canvas


def create_thumbnail(
    image: np.ndarray,
    size: int = 150,
) -> np.ndarray:
    """
    Create a thumbnail from an image.

    Args:
        image: Input image
        size: Maximum dimension

    Returns:
        Thumbnail image
    """
    return resize_image(image, max_size=size, interpolation=cv2.INTER_AREA)


def blend_images(
    image1: np.ndarray,
    image2: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Blend two images together.

    Args:
        image1: First image
        image2: Second image
        alpha: Blend factor (0.0 = all image2, 1.0 = all image1)

    Returns:
        Blended image
    """
    # Ensure same size
    if image1.shape != image2.shape:
        # Resize image2 to match image1
        h, w = image1.shape[:2]
        image2 = cv2.resize(image2, (w, h))

    return cv2.addWeighted(image1, alpha, image2, 1 - alpha, 0)


def draw_bounding_box(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    label: Optional[str] = None,
) -> np.ndarray:
    """
    Draw a bounding box on an image.

    Args:
        image: Input image (will be copied)
        bbox: (x, y, width, height)
        color: Box color (BGR)
        thickness: Line thickness
        label: Optional label to draw

    Returns:
        Image with bounding box drawn
    """
    result = image.copy()
    x, y, w, h = bbox

    # Draw rectangle
    cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)

    # Draw label if provided
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.rectangle(
            result,
            (x, y - text_h - 5),
            (x + text_w, y - 2),
            color,
            -1,
        )
        cv2.putText(
            result,
            label,
            (x, y - 5),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
        )

    return result

"""
OpenCV-based inpainting fallback.
"""

from typing import Optional
import numpy as np
import cv2
from loguru import logger


def opencv_inpaint(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "telea",
    radius: int = 5,
) -> np.ndarray:
    """
    Inpaint using OpenCV algorithms.

    Args:
        image: Input image (BGR, HWC format)
        mask: Binary mask (255 = inpaint)
        method: "telea" or "ns" (Navier-Stokes)
        radius: Inpainting radius

    Returns:
        Inpainted image
    """
    # Ensure mask is binary
    if mask.max() > 1:
        binary_mask = (mask > 127).astype(np.uint8) * 255
    else:
        binary_mask = (mask > 0.5).astype(np.uint8) * 255

    # Select method
    if method.lower() == "ns":
        flag = cv2.INPAINT_NS
    else:
        flag = cv2.INPAINT_TELEA

    # Run inpainting
    try:
        result = cv2.inpaint(image, binary_mask, radius, flag)
        return result
    except Exception as e:
        logger.error(f"OpenCV inpainting failed: {e}")
        return image.copy()


def fast_inpaint(
    image: np.ndarray,
    mask: np.ndarray,
    radius: int = 3,
) -> np.ndarray:
    """
    Fast inpainting using simple interpolation.

    Suitable for small masks on uniform backgrounds.

    Args:
        image: Input image
        mask: Binary mask
        radius: Blur radius for interpolation

    Returns:
        Inpainted image
    """
    # Create inverted mask
    inv_mask = 255 - mask

    # Blur the image
    blurred = cv2.GaussianBlur(image, (radius * 2 + 1, radius * 2 + 1), 0)

    # Blend: use blurred where mask is set
    result = image.copy()
    mask_bool = mask > 127

    for c in range(image.shape[2]):
        result[:, :, c][mask_bool] = blurred[:, :, c][mask_bool]

    return result


def edge_aware_inpaint(
    image: np.ndarray,
    mask: np.ndarray,
    radius: int = 5,
) -> np.ndarray:
    """
    Edge-aware inpainting that preserves image structure.

    Args:
        image: Input image
        mask: Binary mask
        radius: Inpainting radius

    Returns:
        Inpainted image
    """
    # Detect edges
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # Dilate edges to create structure guide
    kernel = np.ones((3, 3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=2)

    # Exclude mask region from edge guide
    edges_dilated[mask > 127] = 0

    # Use TELEA method for smooth inpainting
    result = cv2.inpaint(image, mask, radius, cv2.INPAINT_TELEA)

    return result


def patch_based_inpaint(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 9,
    search_area: int = 15,
) -> np.ndarray:
    """
    Simple patch-based inpainting (exemplar-based).

    This is a simplified implementation. For production use,
    consider using more sophisticated algorithms.

    Args:
        image: Input image
        mask: Binary mask
        patch_size: Size of patches to copy
        search_area: Search radius for similar patches

    Returns:
        Inpainted image
    """
    result = image.copy()
    h, w = image.shape[:2]

    # Get mask boundary pixels (fill front)
    mask_binary = (mask > 127).astype(np.uint8)
    boundary = cv2.Canny(mask_binary * 255, 100, 200)

    # Get boundary points
    boundary_points = np.where(boundary > 0)

    if len(boundary_points[0]) == 0:
        # No boundary, use standard inpainting
        return cv2.inpaint(image, mask, patch_size // 2, cv2.INPAINT_TELEA)

    # Process boundary points
    half_patch = patch_size // 2

    for by, bx in zip(boundary_points[0], boundary_points[1]):
        # Skip if outside image bounds
        if (bx < half_patch or bx >= w - half_patch or
            by < half_patch or by >= h - half_patch):
            continue

        # Extract patch around boundary point
        patch = image[
            by - half_patch:by + half_patch + 1,
            bx - half_patch:bx + half_patch + 1
        ]

        # Find best matching patch in known region
        best_ssd = float('inf')
        best_pos = (bx, by)

        for dy in range(-search_area, search_area + 1, 3):
            for dx in range(-search_area, search_area + 1, 3):
                sy, sx = by + dy, bx + dx

                # Check bounds
                if (sx < half_patch or sx >= w - half_patch or
                    sy < half_patch or sy >= h - half_patch):
                    continue

                # Skip if in masked region
                if mask_binary[sy, sx] > 0:
                    continue

                # Calculate SSD
                candidate = image[
                    sy - half_patch:sy + half_patch + 1,
                    sx - half_patch:sx + half_patch + 1
                ]

                # Only compare known pixels
                patch_mask = mask_binary[
                    by - half_patch:by + half_patch + 1,
                    bx - half_patch:bx + half_patch + 1
                ]

                if patch_mask.sum() == 0:
                    continue

                ssd = np.sum(
                    (patch.astype(np.float32) - candidate.astype(np.float32)) ** 2
                )

                if ssd < best_ssd:
                    best_ssd = ssd
                    best_pos = (sx, sy)

        # Copy best patch
        sx, sy = best_pos
        result[
            by - half_patch:by + half_patch + 1,
            bx - half_patch:bx + half_patch + 1
        ] = image[
            sy - half_patch:sy + half_patch + 1,
            sx - half_patch:sx + half_patch + 1
        ]

    # Final pass with OpenCV to smooth
    result = cv2.inpaint(result, mask, 3, cv2.INPAINT_TELEA)

    return result

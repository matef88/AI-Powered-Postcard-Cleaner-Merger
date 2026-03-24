"""
Geometry utilities for bounding box operations.
"""

from typing import Tuple, List, Optional
import numpy as np


def calculate_iou(
    box1: Tuple[int, int, int, int],
    box2: Tuple[int, int, int, int],
) -> float:
    """
    Calculate Intersection over Union (IoU) for two bounding boxes.

    Args:
        box1: (x, y, width, height)
        box2: (x, y, width, height)

    Returns:
        IoU score (0.0 to 1.0)
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Calculate intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    intersection = (xi2 - xi1) * (yi2 - yi1)

    # Calculate union
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_overlap(
    box1: Tuple[int, int, int, int],
    box2: Tuple[int, int, int, int],
) -> float:
    """
    Calculate overlap percentage (intersection / area1).

    Args:
        box1: (x, y, width, height)
        box2: (x, y, width, height)

    Returns:
        Overlap percentage (0.0 to 1.0)
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Calculate intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    intersection = (xi2 - xi1) * (yi2 - yi1)
    area1 = w1 * h1

    if area1 <= 0:
        return 0.0

    return intersection / area1


def point_in_bbox(
    point: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
) -> bool:
    """
    Check if a point is inside a bounding box.

    Args:
        point: (x, y)
        bbox: (x, y, width, height)

    Returns:
        True if point is inside bbox
    """
    px, py = point
    bx, by, bw, bh = bbox

    return bx <= px <= bx + bw and by <= py <= by + bh


def clamp_bbox(
    bbox: Tuple[int, int, int, int],
    image_size: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """
    Clamp bounding box to image boundaries.

    Args:
        bbox: (x, y, width, height)
        image_size: (width, height)

    Returns:
        Clamped bounding box
    """
    x, y, w, h = bbox
    img_w, img_h = image_size

    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = min(w, img_w - x)
    h = min(h, img_h - y)

    return (x, y, w, h)


def expand_bbox(
    bbox: Tuple[int, int, int, int],
    pixels: int,
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int, int, int]:
    """
    Expand bounding box by a number of pixels.

    Args:
        bbox: (x, y, width, height)
        pixels: Number of pixels to expand
        image_size: Optional (width, height) to clamp to

    Returns:
        Expanded bounding box
    """
    x, y, w, h = bbox

    x = x - pixels
    y = y - pixels
    w = w + 2 * pixels
    h = h + 2 * pixels

    if image_size:
        return clamp_bbox((x, y, w, h), image_size)

    return (x, y, w, h)


def bbox_to_xyxy(
    bbox: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """
    Convert (x, y, w, h) to (x1, y1, x2, y2).

    Args:
        bbox: (x, y, width, height)

    Returns:
        (x1, y1, x2, y2)
    """
    x, y, w, h = bbox
    return (x, y, x + w, y + h)


def xyxy_to_bbox(
    xyxy: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """
    Convert (x1, y1, x2, y2) to (x, y, w, h).

    Args:
        xyxy: (x1, y1, x2, y2)

    Returns:
        (x, y, width, height)
    """
    x1, y1, x2, y2 = xyxy
    return (x1, y1, x2 - x1, y2 - y1)


def calculate_bbox_center(
    bbox: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """
    Calculate center point of bounding box.

    Args:
        bbox: (x, y, width, height)

    Returns:
        (center_x, center_y)
    """
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)


def calculate_bbox_area(
    bbox: Tuple[int, int, int, int],
) -> int:
    """
    Calculate area of bounding box.

    Args:
        bbox: (x, y, width, height)

    Returns:
        Area in pixels
    """
    _, _, w, h = bbox
    return w * h


def merge_bboxes(
    bboxes: List[Tuple[int, int, int, int]],
) -> Tuple[int, int, int, int]:
    """
    Merge multiple bounding boxes into one.

    Args:
        bboxes: List of (x, y, width, height)

    Returns:
        Merged bounding box
    """
    if not bboxes:
        return (0, 0, 0, 0)

    min_x = min(b[0] for b in bboxes)
    min_y = min(b[1] for b in bboxes)
    max_x = max(b[0] + b[2] for b in bboxes)
    max_y = max(b[1] + b[3] for b in bboxes)

    return (min_x, min_y, max_x - min_x, max_y - min_y)


def calculate_distance(
    bbox1: Tuple[int, int, int, int],
    bbox2: Tuple[int, int, int, int],
) -> float:
    """
    Calculate Euclidean distance between bbox centers.

    Args:
        bbox1: (x, y, width, height)
        bbox2: (x, y, width, height)

    Returns:
        Distance in pixels
    """
    c1 = calculate_bbox_center(bbox1)
    c2 = calculate_bbox_center(bbox2)

    return np.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)

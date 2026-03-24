"""
Image preprocessing and postprocessing for detection models.
"""

from typing import Tuple, List, Optional
import numpy as np
import cv2


def preprocess_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (1024, 1024),
    normalize: bool = True,
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, Tuple[float, float, int, int, float]]:
    """
    Preprocess image for model inference.

    Args:
        image: Input image (BGR, HWC format)
        target_size: Target (width, height)
        normalize: Whether to normalize to [0, 1]
        dtype: Output dtype

    Returns:
        Tuple of (input_tensor, scale_factors)
        scale_factors: (scale_x, scale_y, pad_w, pad_h, scale)
    """
    # Store original shape
    orig_h, orig_w = image.shape[:2]
    target_w, target_h = target_size

    # Calculate scale to fit within target while maintaining aspect ratio
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create padded canvas
    canvas = np.zeros((target_h, target_w, 3), dtype=image.dtype)

    # Calculate padding
    pad_w = (target_w - new_w) // 2
    pad_h = (target_h - new_h) // 2

    # Place resized image on canvas
    canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    # Convert to RGB if needed (models typically expect RGB)
    if canvas.shape[2] == 3:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    # Normalize
    if normalize:
        canvas = canvas.astype(dtype) / 255.0

    # Add batch dimension
    input_tensor = canvas[np.newaxis, ...]

    # Scale factors for postprocessing
    scale_factors = (1.0 / scale, 1.0 / scale, pad_w, pad_h, scale)

    return input_tensor, scale_factors


def postprocess_detections(
    detection_output: np.ndarray,
    original_shape: Tuple[int, int],
    scale_factors: Tuple[float, float, int, int, float],
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    max_detections: int = 50,
) -> List['BoundingBox']:
    """
    Postprocess raw detection output to bounding boxes.

    Args:
        detection_output: Raw model output (batch, num_boxes, 6+)
        original_shape: (height, width) of original image
        scale_factors: (scale_x, scale_y, pad_w, pad_h, scale)
        confidence_threshold: Minimum confidence
        iou_threshold: IoU threshold for NMS
        max_detections: Maximum number of detections

    Returns:
        List of BoundingBox objects
    """
    from src.detection.models import BoundingBox

    scale_x, scale_y, pad_w, pad_h, scale = scale_factors
    orig_h, orig_w = original_shape

    # Remove batch dimension if present
    if len(detection_output.shape) == 3:
        detection_output = detection_output[0]

    boxes = []

    for detection in detection_output:
        if len(detection) < 5:
            continue

        # Parse detection (x_center, y_center, width, height, confidence, class_id)
        x_c, y_c, w, h, conf = detection[:5]

        if conf < confidence_threshold:
            continue

        # Convert from normalized coordinates
        x_c = (x_c - pad_w) / scale
        y_c = (y_c - pad_h) / scale
        w = w / scale
        h = h / scale

        # Convert center to corner
        x1 = int(x_c - w / 2)
        y1 = int(y_c - h / 2)

        # Clamp to image bounds
        x1 = max(0, min(x1, orig_w - 1))
        y1 = max(0, min(y1, orig_h - 1))
        x2 = min(orig_w, int(x_c + w / 2))
        y2 = min(orig_h, int(y_c + h / 2))

        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            continue

        # Get class ID if available
        class_id = int(detection[5]) if len(detection) > 5 else 0

        boxes.append(BoundingBox(
            x=x1,
            y=y1,
            width=width,
            height=height,
            confidence=float(conf),
            class_id=class_id,
            class_name=_get_class_name(class_id),
        ))

    # Apply NMS
    if len(boxes) > 0:
        boxes = apply_nms(boxes, iou_threshold)

    # Sort by confidence and limit
    boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    boxes = boxes[:max_detections]

    return boxes


def postprocess_segmentation(
    detection_output: np.ndarray,
    mask_output: Optional[np.ndarray],
    original_shape: Tuple[int, int],
    scale_factors: Tuple[float, float, int, int, float],
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    max_detections: int = 50,
) -> Tuple[List['BoundingBox'], List[np.ndarray]]:
    """
    Postprocess raw segmentation output to boxes and masks.

    Args:
        detection_output: Raw detection output
        mask_output: Raw mask output (or None)
        original_shape: (height, width) of original image
        scale_factors: Scale factors from preprocessing
        confidence_threshold: Minimum confidence
        iou_threshold: IoU threshold for NMS
        max_detections: Maximum detections

    Returns:
        Tuple of (boxes, masks)
    """
    # Get boxes first
    boxes = postprocess_detections(
        detection_output,
        original_shape,
        scale_factors,
        confidence_threshold,
        iou_threshold,
        max_detections,
    )

    masks = []

    if mask_output is None or len(boxes) == 0:
        return boxes, masks

    # Process masks for each box
    orig_h, orig_w = original_shape

    for i, box in enumerate(boxes):
        if i >= mask_output.shape[0]:
            masks.append(None)
            continue

        # Get mask for this detection
        mask = mask_output[i]

        # Resize mask to original image size
        if len(mask.shape) == 2:
            mask = cv2.resize(mask.astype(np.uint8), (orig_w, orig_h))
        else:
            mask = cv2.resize(
                mask.transpose(1, 2, 0).astype(np.uint8),
                (orig_w, orig_h)
            ).transpose(2, 0, 1)

        # Threshold mask
        if mask.dtype != np.uint8:
            mask = (mask > 0.5).astype(np.uint8) * 255

        masks.append(mask)

    return boxes, masks


def apply_nms(
    boxes: List['BoundingBox'],
    iou_threshold: float,
) -> List['BoundingBox']:
    """
    Apply Non-Maximum Suppression.

    Args:
        boxes: List of bounding boxes
        iou_threshold: IoU threshold

    Returns:
        Filtered list of boxes
    """
    if len(boxes) <= 1:
        return boxes

    # Convert to format for cv2 NMS
    cv_boxes = [[b.x, b.y, b.width, b.height] for b in boxes]
    confidences = [b.confidence for b in boxes]

    indices = cv2.dnn.NMSBoxes(
        cv_boxes,
        confidences,
        score_threshold=0.0,
        nms_threshold=iou_threshold,
    )

    if len(indices) > 0:
        if isinstance(indices[0], (list, np.ndarray)):
            indices = [i[0] for i in indices]
        return [boxes[i] for i in indices]

    return boxes


def _get_class_name(class_id: int) -> str:
    """Get class name from ID."""
    # Default class mapping for number segmentation
    CLASS_NAMES = {
        0: "pencil_number",
        1: "pen_number",
        2: "printed_number",
        3: "stamp",
    }
    return CLASS_NAMES.get(class_id, f"class_{class_id}")

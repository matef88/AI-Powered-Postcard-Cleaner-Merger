"""
Number detector/segmentor using YOLOv8-seg via ONNX Runtime.
"""

import time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import cv2
from loguru import logger

from src.core.config import Config
from src.core.exceptions import ModelLoadError, DetectionError
from src.detection.models import BoundingBox, DetectionResult, SegmentationResult
from src.detection.preprocessor import preprocess_image, postprocess_detections, postprocess_segmentation
from src.gpu.directml_runtime import DirectMLRuntime


class NumberSegmentor:
    """
    Detect and segment numbers in images using YOLOv8-seg.

    Supports:
    - ONNX model inference via DirectML
    - Instance segmentation with pixel-level masks
    - Batch processing
    """

    def __init__(
        self,
        config: Config,
        gpu_runtime: Optional[DirectMLRuntime] = None,
    ):
        """
        Initialize number segmentor.

        Args:
            config: Application configuration
            gpu_runtime: GPU runtime instance (creates one if None)
        """
        self.config = config
        self.gpu_runtime = gpu_runtime or DirectMLRuntime()

        # Configuration
        self.model_path = config.get("detection.model_path", "models/number_segmentor.onnx")
        self.confidence_threshold = config.get("detection.confidence_threshold", 0.5)
        self.iou_threshold = config.get("detection.iou_threshold", 0.45)
        self.input_size = config.get("detection.input_size", 1024)
        self.max_detections = config.get("detection.max_detections", 50)

        # Session (lazy loaded)
        self._session = None
        self._input_name = None
        self._output_names = None
        self._has_mask_output = False

    def _load_model(self) -> None:
        """Load ONNX model."""
        if self._session is not None:
            return

        model_path = Path(self.model_path)
        if not model_path.exists():
            raise ModelLoadError(
                str(model_path),
                "Model file not found. Please download or train the model."
            )

        try:
            self._session = self.gpu_runtime.create_session(str(model_path))

            # Get input/output info
            inputs = self._session.get_inputs()
            outputs = self._session.get_outputs()

            self._input_name = inputs[0].name
            self._output_names = [o.name for o in outputs]

            # Check if model has mask output (segmentation model)
            self._has_mask_output = len(outputs) > 1

            # Log model info
            input_shape = inputs[0].shape
            model_type = "segmentation" if self._has_mask_output else "detection"
            logger.info(
                f"Loaded {model_type} model: {model_path.name} "
                f"(input: {input_shape}, outputs: {len(outputs)})"
            )

        except Exception as e:
            raise ModelLoadError(str(model_path), str(e))

    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        Detect numbers in a single image (bounding boxes only).

        Args:
            image: Input image (BGR or RGB, HWC format)

        Returns:
            DetectionResult with bounding boxes
        """
        self._load_model()

        start_time = time.time()

        try:
            # Preprocess
            original_shape = image.shape[:2]  # (H, W)
            input_tensor, scale_factors = preprocess_image(
                image,
                target_size=(self.input_size, self.input_size),
            )

            # Run inference
            outputs = self.gpu_runtime.run(
                self._session,
                {self._input_name: input_tensor}
            )

            # Postprocess (boxes only)
            boxes = postprocess_detections(
                outputs[0],  # First output is detection boxes
                original_shape=original_shape,
                scale_factors=scale_factors,
                confidence_threshold=self.confidence_threshold,
                iou_threshold=self.iou_threshold,
                max_detections=self.max_detections,
            )

            inference_time = (time.time() - start_time) * 1000
            logger.debug(
                f"Detection: {len(boxes)} numbers in {inference_time:.1f}ms"
            )

            return DetectionResult(
                boxes=boxes,
                image_shape=image.shape,
                inference_time_ms=inference_time,
            )

        except Exception as e:
            logger.error(f"Detection failed: {e}")
            raise DetectionError("unknown", str(e))

    def segment(self, image: np.ndarray) -> SegmentationResult:
        """
        Segment numbers in a single image (boxes + masks).

        Args:
            image: Input image (BGR or RGB, HWC format)

        Returns:
            SegmentationResult with bounding boxes and masks
        """
        self._load_model()

        if not self._has_mask_output:
            # Fall back to detection-only
            det_result = self.detect(image)
            return SegmentationResult(
                boxes=det_result.boxes,
                masks=[],  # No masks from detection model
                combined_mask=None,
                image_shape=image.shape,
                inference_time_ms=det_result.inference_time_ms,
            )

        start_time = time.time()

        try:
            # Preprocess
            original_shape = image.shape[:2]  # (H, W)
            input_tensor, scale_factors = preprocess_image(
                image,
                target_size=(self.input_size, self.input_size),
            )

            # Run inference
            outputs = self.gpu_runtime.run(
                self._session,
                {self._input_name: input_tensor}
            )

            # Postprocess boxes and masks
            boxes, masks = postprocess_segmentation(
                detection_output=outputs[0],
                mask_output=outputs[1] if len(outputs) > 1 else None,
                original_shape=original_shape,
                scale_factors=scale_factors,
                confidence_threshold=self.confidence_threshold,
                iou_threshold=self.iou_threshold,
                max_detections=self.max_detections,
            )

            # Create combined mask for inpainting
            combined_mask = None
            if masks:
                combined_mask = np.zeros(original_shape, dtype=np.uint8)
                for mask in masks:
                    combined_mask = np.maximum(combined_mask, mask)

            inference_time = (time.time() - start_time) * 1000
            logger.debug(
                f"Segmentation: {len(boxes)} numbers, "
                f"{len(masks)} masks in {inference_time:.1f}ms"
            )

            return SegmentationResult(
                boxes=boxes,
                masks=masks,
                combined_mask=combined_mask,
                image_shape=image.shape,
                inference_time_ms=inference_time,
            )

        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            raise DetectionError("segmentation", str(e))

    def get_inpainting_mask(
        self,
        image: np.ndarray,
        dilation: int = 5,
    ) -> Tuple[np.ndarray, List[BoundingBox]]:
        """
        Get a combined mask ready for inpainting.

        Args:
            image: Input image
            dilation: Pixels to expand the mask

        Returns:
            Tuple of (mask, boxes)
        """
        result = self.segment(image)

        if result.combined_mask is not None:
            mask = result.combined_mask
        else:
            # Create mask from bounding boxes (fallback)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for box in result.boxes:
                x, y, w, h = box.x, box.y, box.width, box.height
                mask[y:y+h, x:x+w] = 255

        # Apply dilation
        if dilation > 0:
            kernel = np.ones((dilation * 2 + 1, dilation * 2 + 1), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)

        return mask, result.boxes

    def detect_batch(self, images: List[np.ndarray]) -> List[DetectionResult]:
        """
        Detect numbers in a batch of images.

        Args:
            images: List of input images

        Returns:
            List of DetectionResult objects
        """
        self._load_model()

        if not images:
            return []

        start_time = time.time()

        try:
            # Preprocess all images
            batch_tensors = []
            original_shapes = []
            scale_factors_list = []

            for image in images:
                original_shapes.append(image.shape[:2])
                tensor, scale_factors = preprocess_image(
                    image,
                    target_size=(self.input_size, self.input_size),
                )
                batch_tensors.append(tensor[0])  # Remove batch dim
                scale_factors_list.append(scale_factors)

            # Stack into batch
            batch_input = np.stack(batch_tensors, axis=0)

            # Run inference
            outputs = self.gpu_runtime.run(
                self._session,
                {self._input_name: batch_input}
            )

            # Postprocess each image
            results = []
            for i in range(len(images)):
                # Extract outputs for this image
                image_output = outputs[0][i:i+1]

                boxes = postprocess_detections(
                    image_output,
                    original_shape=original_shapes[i],
                    scale_factors=scale_factors_list[i],
                    confidence_threshold=self.confidence_threshold,
                    iou_threshold=self.iou_threshold,
                    max_detections=self.max_detections,
                )

                results.append(DetectionResult(
                    boxes=boxes,
                    image_shape=(*original_shapes[i], 3),
                    inference_time_ms=0,  # Will set aggregate time
                ))

            inference_time = (time.time() - start_time) * 1000
            total_detections = sum(len(r.boxes) for r in results)
            logger.debug(
                f"Batch detection: {total_detections} numbers in "
                f"{len(images)} images, {inference_time:.1f}ms"
            )

            # Update inference times
            per_image_time = inference_time / len(images)
            for result in results:
                result.inference_time_ms = per_image_time

            return results

        except Exception as e:
            logger.error(f"Batch detection failed: {e}")
            raise DetectionError("batch", str(e))

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._session is not None

    def has_segmentation(self) -> bool:
        """Check if model supports segmentation."""
        self._load_model()
        return self._has_mask_output

    def unload(self) -> None:
        """Unload model from memory."""
        if self._session is not None:
            self.gpu_runtime.remove_session(self.model_path)
            self._session = None
            logger.info("Segmentation model unloaded")

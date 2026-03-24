"""
Inpainting using LaMa and OpenCV fallback.
"""

import time
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import cv2
from loguru import logger

from src.core.config import Config
from src.core.exceptions import InpaintingError
from src.inpainting.mask_generator import MaskGenerator
from src.inpainting.opencv_fallback import opencv_inpaint
from src.inpainting.background_analyzer import BackgroundAnalyzer
from src.gpu.directml_runtime import DirectMLRuntime


from src.utils.image_utils import resize_image


class Inpainter:
    """
    Inpaint images to remove numbers using LaMa or OpenCV.

    Features:
    - LaMa (Large Mask) model for high-quality inpainting
    - OpenCV fallback for simple backgrounds
    - Adaptive method selection based on complexity
    """

    def __init__(
        self,
        config: Config,
        gpu_runtime: Optional[DirectMLRuntime] = None,
    ):
        """
        Initialize inpainter.

        Args:
            config: Application configuration
            gpu_runtime: GPU runtime instance
        """
        self.config = config
        self.gpu_runtime = gpu_runtime or DirectMLRuntime()

        # Configuration
        self.method = config.get("inpainting.method", "adaptive")
        self.lama_model_path = config.get("inpainting.lama_model")
        self.lama_small_path = config.get("inpainting.lama_small_model")
        self.mask_dilation = config.get("inpainting.mask_dilation", 10)
        self.complexity_threshold = config.get("inpainting.complexity_threshold", 0.3)
        self.opencv_method = config.get("inpainting.opencv_method", "telea")
        self.opencv_radius = config.get("inpainting.opencv_radius", 5)

        # Components
        self.mask_generator = MaskGenerator(dilation=self.mask_dilation)
        self.bg_analyzer = BackgroundAnalyzer()

        # Session (lazy loaded)
        self._session = None
        self._input_names = None
        self._output_names = None

    def _load_model(self) -> bool:
        """
        Load LaMa model.

        Returns:
            True if loaded successfully, False if not available
        """
        if self._session is not None:
            return True

        # Try to load LaMa model
        model_path = self.lama_model_path or self.lama_small_path

        if not model_path or not Path(model_path).exists():
            logger.warning("LaMa model not found, using OpenCV fallback")
            return False

        try:
            self._session = self.gpu_runtime.create_session(model_path)

            # Get input/output info
            inputs = self._session.get_inputs()
            outputs = self._session.get_outputs()

            self._input_names = [i.name for i in inputs]
            self._output_names = [o.name for o in outputs]

            logger.info(f"Loaded LaMa model: {Path(model_path).name}")
            return True

        except Exception as e:
            logger.warning(f"Failed to load LaMa model: {e}")
            return False

    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        force_method: Optional[str] = None,
    ) -> np.ndarray:
        """
        Inpaint masked regions of image.

        Args:
            image: Input image (BGR, HWC)
            mask: Binary mask (255 = inpaint)
            force_method: Force specific method ("lama", "opencv")

        Returns:
            Inpainted image
        """
        if mask.sum() == 0:
            logger.debug("Empty mask, returning original image")
            return image.copy()

        start_time = time.time()

        # Determine method
        method = force_method or self.method

        if method == "adaptive":
            method = self._select_method(image, mask)

        # Run inpainting
        if method == "lama":
            result = self._inpaint_lama(image, mask)
        else:
            result = self._inpaint_opencv(image, mask)

        inference_time = (time.time() - start_time) * 1000
        logger.debug(f"Inpainting ({method}): {inference_time:.1f}ms")

        return result

    def _select_method(self, image: np.ndarray, mask: np.ndarray) -> str:
        """
        Select best inpainting method based on background complexity.

        Args:
            image: Input image
            mask: Inpainting mask

        Returns:
            Method name ("lama" or "opencv")
        """
        # Check if LaMa is available
        if not self._load_model():
            return "opencv"

        # Analyze background complexity
        complexity = self.bg_analyzer.analyze(image, mask)

        if complexity < self.complexity_threshold:
            logger.debug(f"Simple background (complexity={complexity:.2f}), using OpenCV")
            return "opencv"
        else:
            logger.debug(f"Complex background (complexity={complexity:.2f}), using LaMa")
            return "lama"

    def _inpaint_lama(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Inpaint using LaMa model.

        Args:
            image: Input image (BGR)
            mask: Binary mask

        Returns:
            Inpainted image
        """
        if not self._load_model():
            logger.warning("LaMa not available, falling back to OpenCV")
            return self._inpaint_opencv(image, mask)

        try:
            # Preprocess for LaMa
            # LaMa expects RGB, normalized, NCHW format
            original_shape = image.shape[:2]

            # Resize to model input size (typically 512x512)
            input_size = 512
            image_resized = cv2.resize(image, (input_size, input_size))
            mask_resized = cv2.resize(mask, (input_size, input_size))

            # Convert BGR to RGB and normalize
            image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
            image_norm = image_rgb.astype(np.float32) / 255.0

            # Normalize mask
            mask_norm = mask_resized.astype(np.float32) / 255.0

            # NCHW format
            image_input = np.transpose(image_norm, (2, 0, 1))[np.newaxis, ...]
            mask_input = mask_norm[np.newaxis, np.newaxis, ...]

            # Run inference
            outputs = self.gpu_runtime.run(
                self._session,
                {
                    self._input_names[0]: image_input,
                    self._input_names[1]: mask_input,
                }
            )

            # Postprocess
            result = outputs[0][0]  # Remove batch dimension
            result = np.transpose(result, (1, 2, 0))  # CHW -> HWC
            result = (result * 255).clip(0, 255).astype(np.uint8)

            # Convert back to BGR
            result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

            # Resize back to original size
            result = cv2.resize(result, (original_shape[1], original_shape[0]))

            return result

        except Exception as e:
            logger.error(f"LaMa inpainting failed: {e}")
            logger.warning("Falling back to OpenCV")
            return self._inpaint_opencv(image, mask)

    def _inpaint_opencv(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Inpaint using OpenCV.

        Args:
            image: Input image
            mask: Binary mask

        Returns:
            Inpainted image
        """
        return opencv_inpaint(
            image,
            mask,
            method=self.opencv_method,
            radius=self.opencv_radius,
        )

    def generate_mask(
        self,
        image_shape: Tuple[int, int],
        regions: List[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        """
        Generate inpainting mask from regions.

        Args:
            image_shape: (height, width)
            regions: List of (x, y, w, h) bounding boxes

        Returns:
            Binary mask
        """
        return self.mask_generator.generate(image_shape, regions)

    def is_loaded(self) -> bool:
        """Check if LaMa model is loaded."""
        return self._session is not None

    def unload(self) -> None:
        """Unload model from memory."""
        if self._session is not None and self.lama_model_path:
            self.gpu_runtime.remove_session(self.lama_model_path)
        self._session = None
        logger.info("Inpainting model unloaded")

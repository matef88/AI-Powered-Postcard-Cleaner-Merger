"""
Pipeline Manager for Postcard Cleaner V2.

Orchestrates the four processing modes:
- MERGE: Pure merge (Front+Back -> Texture). No AI.
- EXPAND: Single image -> Texture margin. No AI.
- CLEAN: AI Cleaning (Back only). No Merge.
- FULL: Align -> Clean -> Merge.
"""

from enum import Enum
from typing import List, Optional, Union
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np
from loguru import logger

from src.core.alignment import AlignmentEngine
from src.core.texture import TextureEngine, MarginConfig, MarginType
from src.core.pipeline import Pipeline
from src.formatting.merger import PostcardMerger, MergeLayout
from src.utils.image_utils import load_image, save_image, resize_image


class ProcessingMode(Enum):
    MERGE = "merge"     # Raw F + Raw B -> Texture
    EXPAND = "expand"   # Raw Image -> Texture
    CLEAN = "clean"     # Raw Back -> Cleaned Back (No Merge)
    FULL = "full"       # Align F/B -> Clean B -> Merge


@dataclass
class JobItem:
    """Represents a single processing job (can be pair or single)."""
    id: str
    paths: List[str]  # [path] for single, [front, back] for pair
    is_pair: bool
    status: str = "pending"
    output_path: Optional[str] = None


class PipelineManager:
    """
    Central controller for Hybrid V2 workflow.
    Delegates to AlignmentEngine, TextureEngine, and legacy Pipeline components.
    """

    def __init__(self, legacy_pipeline: Optional[Pipeline] = None):
        self.pipeline = legacy_pipeline  # For AI access (Segmentor/Inpainter)
        self.alignment_engine = AlignmentEngine()
        self.texture_engine = TextureEngine()

    def process_job(
        self,
        job: JobItem,
        mode: ProcessingMode,
        margin_config: MarginConfig,
        output_dir: Path,
        swap_order: bool = False,
        horizontal_mode: bool = False,
        resize_max: Optional[int] = None,
        target_ar: Optional[float] = None
    ) -> bool:
        """
        Process a single job according to mode.
        """
        try:
            if mode == ProcessingMode.MERGE:
                return self._process_merge(
                    job, margin_config, output_dir, swap_order, horizontal_mode, resize_max, target_ar
                )
            elif mode == ProcessingMode.EXPAND:
                return self._process_expand(job, margin_config, output_dir, resize_max, target_ar)
            elif mode == ProcessingMode.CLEAN:
                return self._process_clean(job, output_dir, resize_max, target_ar)
            elif mode == ProcessingMode.FULL:
                return self._process_full(
                    job, margin_config, output_dir, swap_order, horizontal_mode, resize_max, target_ar
                )
            else:
                logger.error(f"Unknown mode: {mode}")
                return False
        except Exception as e:
            logger.exception(f"Job {job.id} failed: {e}")
            job.status = "failed"
            return False

    def _process_merge(
        self,
        job: JobItem,
        margin_config: MarginConfig,
        output_dir: Path,
        swap_order: bool,
        horizontal_mode: bool,
        resize_max: Optional[int],
        target_ar: Optional[float]
    ) -> bool:
        """Mode A: Pure Merge."""
        if not job.is_pair:
            logger.warning(f"Job {job.id} is not a pair, skipping Merge.")
            return False

        front = load_image(job.paths[0])
        back = load_image(job.paths[1])
        if front is None or back is None:
            return False

        result = self.texture_engine.merge_images(front, back, margin_config, swap_order)
        final_image = result.image

        # Enforce Aspect Ratio (Before Resize)
        if target_ar:
            final_image = self.texture_engine.enforce_aspect_ratio(final_image, target_ar)

        # Resize if requested
        if resize_max:
            final_image = resize_image(final_image, max_size=resize_max, interpolation=cv2.INTER_LANCZOS4)

        save_path = output_dir / f"{job.id}_merged.jpg"
        save_image(final_image, str(save_path))
        job.output_path = str(save_path)
        job.status = "completed"
        return True

    def _process_expand(
        self,
        job: JobItem,
        margin_config: MarginConfig,
        output_dir: Path,
        resize_max: Optional[int],
        target_ar: Optional[float]
    ) -> bool:
        """Mode B: Expand Only."""
        success = True
        processed_count = 0

        for path in job.paths:
            try:
                # Load
                img = load_image(path)
                if img is None:
                    logger.error(f"Failed to load image: {path}")
                    success = False
                    continue

                # Add Base Margin (Texture)
                processed_img = self.texture_engine.expand_image(img, margin_config)

                # Enforce Aspect Ratio (Optional)
                if target_ar:
                    processed_img = self.texture_engine.enforce_aspect_ratio(processed_img, target_ar)

                # Resize (Optional)
                if resize_max:
                    processed_img = resize_image(
                        processed_img, max_size=resize_max, interpolation=cv2.INTER_LANCZOS4
                    )

                # Save
                p = Path(path)
                save_name = f"{p.stem}_expanded.jpg"
                save_path = output_dir / save_name
                save_image(processed_img, str(save_path))
                processed_count += 1

            except Exception as e:
                logger.exception(f"Error expanding {path}: {e}")
                success = False

        if processed_count == 0 and len(job.paths) > 0:
            success = False

        job.status = "completed" if success else "failed"
        return success

    def _process_clean(
        self,
        job: JobItem,
        output_dir: Path,
        resize_max: Optional[int],
        target_ar: Optional[float]
    ) -> bool:
        """Mode C: Clean Only (Back)."""
        # If Pair: Clean Back only.
        # If Single: Clean it (assume it's a back).
        target_path = job.paths[1] if job.is_pair else job.paths[0]

        # We need the AI pipeline components
        if not self.pipeline:
            logger.error("AI Pipeline not initialized for Clean Mode")
            return False

        segmentor = self.pipeline._get_number_segmentor()
        inpainter = self.pipeline._get_inpainter()

        image = load_image(target_path)
        if image is None:
            return False

        # Clean (Segment numbers)
        seg_result = segmentor.segment(image)

        # Collect pencil masks
        pencil_masks = []
        for box_idx, box in enumerate(seg_result.boxes):
            if box.class_name == "pencil_number":
                mask = seg_result.get_mask_for_box(box_idx)
                if mask is not None:
                    pencil_masks.append(mask)

        if not pencil_masks:
            # No pencil marks found, save original
            p = Path(target_path)
            save_path = output_dir / f"{p.stem}_cleaned.jpg"
            save_image(image, str(save_path))
            job.output_path = str(save_path)
            job.status = "completed"
            return True

        # Combine masks
        combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for mask in pencil_masks:
            combined_mask = np.maximum(combined_mask, mask)

        # Inpaint
        cleaned = inpainter.inpaint(image, combined_mask)

        # Resize (Optional)
        if resize_max:
            cleaned = resize_image(cleaned, max_size=resize_max, interpolation=cv2.INTER_LANCZOS4)

        # Save
        p = Path(target_path)
        save_path = output_dir / f"{p.stem}_cleaned.jpg"
        save_image(cleaned, str(save_path))
        job.output_path = str(save_path)
        job.status = "completed"
        return True

    def _process_full(
        self,
        job: JobItem,
        margin_config: MarginConfig,
        output_dir: Path,
        swap_order: bool = False,
        horizontal_mode: bool = False,
        resize_max: Optional[int] = None,
        target_ar: Optional[float] = None
    ) -> bool:
        """Mode D: Full Pipeline."""
        if not job.is_pair:
            logger.warning(f"Job {job.id} is not a pair, skipping Full Pipeline.")
            return False

        # 1. Load Images
        front = load_image(job.paths[0])
        back = load_image(job.paths[1])
        if front is None or back is None:
            return False

        # 2. Clean Back
        if not self.pipeline:
            logger.error("AI Pipeline not initialized for Full Mode")
            return False

        segmentor = self.pipeline._get_number_segmentor()
        inpainter = self.pipeline._get_inpainter()

        # Segment Back
        seg_result = segmentor.segment(back)

        # Collect pencil masks
        pencil_masks = []
        for box_idx, box in enumerate(seg_result.boxes):
            if box.class_name == "pencil_number":
                mask = seg_result.get_mask_for_box(box_idx)
                if mask is not None:
                    pencil_masks.append(mask)

        # Inpaint if pencil marks found
        if pencil_masks:
            combined_mask = np.zeros(back.shape[:2], dtype=np.uint8)
            for mask in pencil_masks:
                combined_mask = np.maximum(combined_mask, mask)
            back = inpainter.inpaint(back, combined_mask)

        # 3. Merge
        result = self.texture_engine.merge_images(front, back, margin_config, swap_order)
        final_image = result.image

        # Enforce Aspect Ratio (Before Resize)
        if target_ar:
            final_image = self.texture_engine.enforce_aspect_ratio(final_image, target_ar)

        # Resize if requested
        if resize_max:
            final_image = resize_image(final_image, max_size=resize_max, interpolation=cv2.INTER_LANCZOS4)

        # Save
        save_path = output_dir / f"{job.id}_full.jpg"
        save_image(final_image, str(save_path))
        job.output_path = str(save_path)
        job.status = "completed"
        return True

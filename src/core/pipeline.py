"""
Main processing pipeline orchestrator.

Coordinates the 4-stage postcard cleaning workflow:
1. Postcard Detection (OBB) - Find postcards in scanner images, classify as front/back
2. Intelligent Pairing - Match front-back pairs using scoring algorithm
3. Presentation Formatting - Extract, deskew, merge, apply margins
4. Number Segmentation - Detect numbers with pencil/pen/printed classification
"""

import time
from pathlib import Path
from typing import List, Optional, Callable, Dict, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from loguru import logger

from src.core.config import Config
from src.core.exceptions import ProcessingError, DetectionError
 from src.detection.models import NumberType, PostcardSide
from src.utils.image_utils import load_image, save_image
from src.core.session import PostcardPair
from src.core.merger import ImageMerger


from src.core.texture import TextureEngine, MarginConfig, MarginType


class PipelineStage(Enum):
    """Current stage in the pipeline."""
    IDLE = "idle"
    DETECTING_POSTCARDS = "detecting_postcards"      # Stage 1
    PAIRING = "pairing"                              # Stage 2
    FORMATTING = "formatting"                        # Stage 3
    SEGMENTING_NUMBERS = "segmenting_numbers"        # Stage 4
    REVIEWING = "reviewing"                          # User review
    INPAINTING = "inpainting"                        # Final processing
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class NumberDetection:
    """A detected number with classification."""
    bbox: Tuple[int, int, int, int]      # (x, y, w, h)
    mask: Optional[np.ndarray] = None    # Pixel mask for inpainting
    confidence: float = 0.0
    number_type: NumberType = NumberType.UNKNOWN
    approved: Optional[bool] = None       # None=pending, True=remove, False=keep
    was_inpainted: bool = False

    @property
    def should_suggest_removal(self) -> bool:
        """Whether this number should be suggested for removal."""
        return self.number_type == NumberType.PENCIL


@dataclass
class ProcessedPostcard:
    """A fully processed postcard (pair or orphan)."""
    id: str
    composite_image: Optional[np.ndarray] = None     # After Stage 3 formatting
    cleaned_image: Optional[np.ndarray] = None       # After inpainting
    numbers: List[NumberDetection] = field(default_factory=list)
    is_pair: bool = True
    front_source: Optional[str] = None
    back_source: Optional[str] = None
    formatted_path: Optional[str] = None             # Path to saved composite
    pairing_score: float = 0.0
    output_path: Optional[str] = None


@dataclass
class PipelineResult:
    """Complete result from pipeline processing."""
    # Processed postcards (pairs + orphans)
    postcards: List[ProcessedPostcard] = field(default_factory=list)

    # Statistics
    total_scanner_images: int = 0
    total_postcards_detected: int = 0
    total_pairs: int = 0
    total_orphans: int = 0
    total_numbers_detected: int = 0
    pencil_numbers: int = 0
    pen_numbers: int = 0
    printed_numbers: int = 0

    # Timing
    stage1_time_ms: float = 0.0
    stage2_time_ms: float = 0.0
    stage3_time_ms: float = 0.0
    stage4_time_ms: float = 0.0
    inpainting_time_ms: float = 0.0
    total_time_ms: float = 0.0

    # Current state
    stage: PipelineStage = PipelineStage.IDLE
    error_message: Optional[str] = None


class Pipeline:
    """
    Main processing pipeline for postcard cleaning.

    4-Stage Architecture:
    1. Postcard Detection (YOLOv8-OBB)
       - Input: Raw scanner images
       - Output: Oriented bounding boxes with front/back classification

    2. Intelligent Pairing (Algorithm)
       - Input: Stage 1 detections
       - Output: Matched front-back pairs + orphans

    3. Presentation Formatting (OpenCV)
       - Input: Paired postcards
       - Output: Extracted, deskewed, merged composites with margins

    4. Number Segmentation with Classification (YOLOv8-seg)
       - Input: Formatted composites
       - Output: Pixel masks with pencil/pen/printed classification

    After Stage 4:
    - Review: User approves/rejects each detection
    - Inpainting: Remove only approved (pencil) marks
    """

    def __init__(self, config: Config):
        """
        Initialize pipeline with configuration.

        Args:
            config: Application configuration
        """
        self.config = config

        # Lazy-loaded components
        self._postcard_detector = None   # Stage 1
        self._matcher = None             # Stage 2
        self._extractor = None           # Stage 3
        self._merger = None              # Stage 3
        self._margin_applicator = None   # Stage 3
        self._number_segmentor = None    # Stage 4
        self._inpainter = None           # Final
        self._gpu_runtime = None
        self._texture_engine = None

        self._image_merger = None

        # Processing mode
        self.mode = config.get("processing.mode", "review")
        self.auto_approve_threshold = config.get("processing.auto_approve_threshold", 0.95)

        # Callbacks
        self._progress_callback: Optional[Callable[[str, float, PipelineStage], None]] = None
        self._stage_callback: Optional[Callable[[PipelineStage], None]] = None

    # =========================================================================
    # Lazy Loading
    # =========================================================================

    def _get_gpu_runtime(self):
        """Get or create GPU runtime."""
        if self._gpu_runtime is None:
            from src.gpu.directml_runtime import DirectMLRuntime
            self._gpu_runtime = DirectMLRuntime(
                device_id=self.config.get("gpu.device_id", 0)
            )
        return self._gpu_runtime

    def _get_postcard_detector(self):
        """Stage 1: Postcard detector."""
        if self._postcard_detector is None:
            from src.detection.postcard_detector import PostcardDetector
            self._postcard_detector = PostcardDetector(
                self.config, self._get_gpu_runtime()
            )
        return self._postcard_detector

    def _get_matcher(self):
        """Stage 2: Postcard matcher."""
        if self._matcher is None:
            from src.pairing.matcher import create_matcher_from_config
            self._matcher = create_matcher_from_config(self.config.to_dict())
        return self._matcher

    def _get_extractor(self):
        """Stage 3: Postcard extractor."""
        if self._extractor is None:
            from src.formatting.extractor import PostcardExtractor
            self._extractor = PostcardExtractor(
                target_dpi=self.config.get("formatting.target_dpi", 300),
                standard_width_inches=self.config.get(
                    "formatting.standard_postcard_width_inches", 5.5
                ),
                standard_height_inches=self.config.get(
                    "formatting.standard_postcard_height_inches", 3.5
                ),
            )
        return self._extractor

    def _get_merger(self):
        """Stage 3: Postcard merger."""
        if self._merger is None:
            from src.formatting.merger import PostcardMerger
            self._merger = PostcardMerger(
                gap_pixels=self.config.get("formatting.gap_pixels", 20),
                gap_color=tuple(self.config.get("formatting.gap_color", [255, 255, 255])),
                background_color=tuple(self.config.get(
                    "formatting.background_color", [255, 255, 255]
                )),
            )
        return self._merger

    def _get_margin_applicator(self):
        """Stage 3: Margin applicator."""
        if self._margin_applicator is None:
            from src.formatting.margins import MarginApplicator
            self._margin_applicator = MarginApplicator()
        return self._margin_applicator

    def _get_number_segmentor(self):
        """Stage 4: Number segmentor."""
        if self._number_segmentor is None:
            from src.detection.detector import NumberSegmentor
            self._number_segmentor = NumberSegmentor(
                self.config, self._get_gpu_runtime()
            )
        return self._number_segmentor

    def _get_inpainter(self):
        """Get inpainter."""
        if self._inpainter is None:
            from src.inpainting.inpainter import Inpainter
            self._inpainter = Inpainter(self.config, self._get_gpu_runtime())
        return self._inpainter

    def _get_texture_engine(self):
        """Get texture engine."""
        if self._texture_engine is None:
            self._texture_engine = TextureEngine()
        return self._texture_engine

    def _get_image_merger(self):
        """Get image merger."""
        if self._image_merger is None:
            self._image_merger = ImageMerger(padding=50)
        return self._image_merger

    # =========================================================================
    # Callbacks
    # =========================================================================

    def set_progress_callback(
        self,
        callback: Callable[[str, float, PipelineStage], None]
    ) -> None:
        """Set callback for progress updates."""
        self._progress_callback = callback

    def set_stage_callback(self, callback: Callable[[PipelineStage], None]) -> None:
        """Set callback for stage changes."""
        self._stage_callback = callback

    def _report_progress(self, message: str, progress: float, stage: PipelineStage) -> None:
        """Report progress to callback if set."""
        if self._progress_callback:
            self._progress_callback(message, progress, stage)

    def _report_stage(self, stage: PipelineStage) -> None:
        """Report stage change."""
        if self._stage_callback:
            self._stage_callback(stage)

    # =========================================================================
    # Main Processing Methods
    # =========================================================================

    def process_scanner_images(
        self,
        image_paths: List[str],
        output_folder: str,
    ) -> PipelineResult:
        """
        Process scanner images through the full 4-stage pipeline.

        Args:
            image_paths: List of paths to scanner images
            output_folder: Path for output images

        Returns:
            PipelineResult with all processed postcards
        """
        result = PipelineResult(total_scanner_images=len(image_paths))
        total_start = time.time()
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)

        # Create temp folder for Stage 3 outputs
        intermediates_path = output_path / "formatted_composites"
        intermediates_path.mkdir(exist_ok=True)

        try:
            # Stage 1: Postcard Detection
            result.stage = PipelineStage.DETECTING_POSTCARDS
            self._report_stage(result.stage)
            stage1_start = time.time()

            detection_results: Dict[str, 'DetectionResult'] = {}

            # Use batch generator for Stage 1
            batch_size = self.config.get("processing.batch_size", 4)
            total_images = len(image_paths)

            for i in range(0, total_images, batch_size):
                batch_paths = image_paths[i : i + batch_size]

                # Report progress
                progress = (i / total_images) * 25
                self._report_progress(
                    f"Detecting postcards in batch {i//batch_size + 1}...",
                    progress,
                    PipelineStage.DETECTING_POSTCARDS,
                )

                # Load only this batch
                batch_images = {}
                for path in batch_paths:
                    img = load_image(path)
                    if img is not None:
                        batch_images[path] = img
                    else:
                        logger.warning(f"Failed to load: {path}")

                # Detect batch
                batch_results = self._stage1_detect_postcards(batch_images)
                detection_results.update(batch_results)

                # Force memory cleanup
                del batch_images

            result.total_postcards_detected = sum(
                len(dr.boxes) for dr in detection_results.values()
            )

            result.stage1_time_ms = (time.time() - stage1_start) * 1000
            logger.info(
                f"Stage 1 complete: {result.total_postcards_detected} postcards "
                f"in {result.stage1_time_ms:.0f}ms"
            )

            # Stage 2: Intelligent Pairing
            result.stage = PipelineStage.PAIRING
            self._report_stage(result.stage)
            stage2_start = time.time()

            pairing_result = self._stage2_pair_postcards(detection_results)
            result.total_pairs = pairing_result.total_pairs
            result.total_orphans = len(pairing_result.orphans)

            result.stage2_time_ms = (time.time() - stage2_start) * 1000
            logger.info(
                f"Stage 2 complete: {result.total_pairs} pairs, "
                f"{result.total_orphans} orphans in {result.stage2_time_ms:.0f}ms"
            )

            # Stage 3 + 4: Formatting AND Segmentation (Streaming)
            result.stage = PipelineStage.FORMATTING
            self._report_stage(result.stage)
            stage3_start = time.time()

            stage4_start = time.time()

            processed_postcards = self._stage3_format_postcards_streaming(
                pairing_result,
                intermediates_path
            )

            result.stage3_time_ms = (time.time() - stage3_start) * 500
            result.stage4_time_ms = (time.time() - stage4_start) * 500

            # Count by type
            for pc in processed_postcards:
                for num in pc.numbers:
                    result.total_numbers_detected += 1
                    if num.number_type == NumberType.PENCIL:
                        result.pencil_numbers += 1
                    elif num.number_type == NumberType.PEN:
                        result.pen_numbers += 1
                    elif num.number_type == NumberType.PRINTED:
                        result.printed_numbers += 1

            logger.info(
                f"Stage 3 & 4 complete (streaming): {len(processed_postcards)} composites "
                f"processed."
            )

            result.postcards = processed_postcards

            # Auto-approve if in auto mode
            if self.mode == "auto":
                result.stage = PipelineStage.INPAINTING
                self._report_stage(result.stage)
                inpaint_start = time.time()

                self._auto_approve_and_inpaint(processed_postcards, output_path)

                result.inpainting_time_ms = (time.time() - inpaint_start) * 1000
                result.stage = PipelineStage.COMPLETED
            else:
                # Waiting for user review
                result.stage = PipelineStage.REVIEWING

            self._report_stage(result.stage)

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            result.stage = PipelineStage.FAILED
            result.error_message = str(e)
            self._report_stage(result.stage)

        result.total_time_ms = (time.time() - total_start) * 1000
        return result

    def detect_single(self, image_path: str) -> 'DetectionResult':
        """
        Detect postcards in a single image (Memory Safe).

        Args:
            image_path: Path to scanner image

        Returns:
            DetectionResult
        """
        image = load_image(image_path)
        if image is None:
            raise ProcessingError(f"Failed to load image: {image_path}")

        detector = self._get_postcard_detector()
        return detector.detect(image)

    def _stage1_detect_postcards(
        self,
        batch_images: Dict[str, np.ndarray]
    ) -> Dict[str, 'DetectionResult']:
        """Run Stage 1 detection on a batch of images."""
        results = {}
        detector = self._get_postcard_detector()

        for path, image in batch_images.items():
            try:
                results[path] = detector.detect(image)
            except Exception as e:
                logger.error(f"Detection failed for {path}: {e}")
                raise DetectionError(path, str(e))

        return results

    def _stage2_pair_postcards(
        self,
        detection_results: Dict[str, 'DetectionResult']
    ) -> 'PairingResult':
        """Run Stage 2 pairing on all detections."""
        matcher = self._get_matcher()
        return matcher.match_from_detection_results(list(detection_results.items()))

    def _stage3_format_postcards_streaming(
        self,
        pairing_result: 'PairingResult',
        intermediates_path: Path
    ) -> List[ProcessedPostcard]:
        """Run Stage 3 & 4 in streaming mode to save RAM."""
        processed = []
        extractor = self._get_extractor()
        segmentor = self._get_number_segmentor()

        merger = self._get_merger()

        margin_applicator = self._get_margin_applicator()

        # Classification map
        NUMBER_CLASS_MAP = {
            "pencil_number": NumberType.PENCIL,
            "pen_number": NumberType.PEN,
            "printed_number": NumberType.PRINTED,
            "stamp": NumberType.UNKNOWN
        }

        # Process pairs
        for pair in pairing_result.pairs:
            try:
                # Load images
                front_img = load_image(pair.front.source_image)
                back_img = load_image(pair.back.source_image)

                if front_img is None or back_img is None:
                    logger.error(f"Failed to load images for pair {pair.id}")
                    continue

                # Extract and deskew
                front_extracted = extractor.extract_from_obb(front_img, pair.front.bbox)
                back_extracted = extractor.extract_from_obb(back_img, pair.back.bbox)

                # Merge
                merged = merger.merge_pair(front_extracted, back_extracted)

                # Apply margins
                template = margin_applicator.get_template_by_name("Simple White")
                if template:
                    final = margin_applicator.apply(merged, template)
                else:
                    final = merged

                # Save intermediate
                save_path = intermediates_path / f"{pair.id}_composite.jpg"
                save_image(final, str(save_path))

                # Create processed postcard
                pc = ProcessedPostcard(
                    id=pair.id,
                    composite_image=final,
                    is_pair=True,
                    front_source=pair.front.source_image,
                    back_source=pair.back.source_image,
                    pairing_score=pair.score,
                    formatted_path=str(save_path)
                )
                # Stage 4: Segment numbers
                seg_result = segmentor.segment(final)
                for box_idx, box in enumerate(seg_result.boxes):
                    mask = seg_result.get_mask_for_box(box_idx) if seg_result.masks else None
                    ntype = NUMBER_CLASS_MAP.get(box.class_name, NumberType.UNKNOWN)
                    if ntype == NumberType.UNKNOWN:
                        ntype = NumberType.PENCIL

                    detection = NumberDetection(
                        bbox=(box.x, box.y, box.width, box.height),
                        mask=mask,
                        confidence=box.confidence,
                        number_type=ntype
                    )
                    pc.numbers.append(detection)
                processed.append(pc)
            except Exception as e:
                logger.error(f"Failed to process pair {pair.id}: {e}")
        return processed

    def _auto_approve_and_inpaint(
        self,
        postcards: List[ProcessedPostcard],
        output_path: Path
    ) -> None:
        """Auto-approve and inpaint all postcards."""
        inpainter = self._get_inpainter()

        for pc in postcards:
            # Auto-approve pencil numbers
            for num in pc.numbers:
                if num.number_type == NumberType.PENCIL:
                    num.approved = True
                else:
                    num.approved = False

            # Inpaint if any approved
            approved_masks = [
                num.mask for num in pc.numbers
                if num.approved and True and num.mask is not None
            ]
            if approved_masks:
                combined_mask = np.zeros(pc.composite_image.shape[:2], dtype=np.uint8)
                for mask in approved_masks:
                    combined_mask = np.maximum(combined_mask, mask)
                pc.cleaned_image = inpainter.inpaint(pc.composite_image, combined_mask)
                # Save result
                output_file = output_path / f"{pc.id}_cleaned.jpg"
                save_image(pc.cleaned_image, str(output_file))
                pc.output_path = str(output_file)

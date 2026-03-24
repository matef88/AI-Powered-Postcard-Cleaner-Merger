"""
Batch processing utilities for GPU operations.
"""

from typing import List, Callable, Optional, Generator, Any
import numpy as np
from loguru import logger

from src.gpu.memory_manager import get_memory_manager


class BatchProcessor:
    """
    Process large datasets in optimized batches.

    Features:
    - Dynamic batch sizing
    - Memory-aware processing
    - Progress callbacks
    """

    def __init__(
        self,
        default_batch_size: int = 4,
        max_batch_size: int = 16,
        memory_aware: bool = True,
    ):
        """
        Initialize batch processor.

        Args:
            default_batch_size: Default batch size
            max_batch_size: Maximum batch size
            memory_aware: Adjust batch size based on memory
        """
        self.default_batch_size = default_batch_size
        self.max_batch_size = max_batch_size
        self.memory_aware = memory_aware
        self.memory_manager = get_memory_manager() if memory_aware else None

        self._current_batch_size = default_batch_size

    def process_batch(
        self,
        items: List[Any],
        process_fn: Callable[[List[Any]], List[Any]],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[Any]:
        """
        Process items in batches.

        Args:
            items: List of items to process
            process_fn: Function to process a batch (returns list of results)
            progress_callback: Callback(completed, total)

        Returns:
            List of processed results
        """
        total = len(items)
        if total == 0:
            return []

        results = []
        processed = 0

        # Calculate batch size
        batch_size = self._calculate_batch_size(items)

        for i in range(0, total, batch_size):
            batch = items[i:i + batch_size]

            # Process batch
            batch_results = process_fn(batch)
            results.extend(batch_results)

            # Update progress
            processed += len(batch)
            if progress_callback:
                progress_callback(processed, total)

            # Memory check
            if self.memory_aware and self.memory_manager:
                if self.memory_manager.check_memory_pressure():
                    self.memory_manager.cleanup()
                    # Reduce batch size
                    self._current_batch_size = max(1, self._current_batch_size // 2)

        return results

    def process_batch_generator(
        self,
        items: List[Any],
        process_fn: Callable[[List[Any]], Generator[List[Any], None, None]],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Generator[List[Any], None, None]:
        """
        Process items in batches with generator.

        Args:
            items: List of items to process
            process_fn: Generator function to process a batch
            progress_callback: Callback(completed, total)

        Yields:
            Results from each batch
        """
        total = len(items)
        if total == 0:
            return

        processed = 0
        batch_size = self._calculate_batch_size(items)

        for i in range(0, total, batch_size):
            batch = items[i:i + batch_size]

            # Process batch
            yield from process_fn(batch)

            # Update progress
            processed += len(batch)
            if progress_callback:
                progress_callback(processed, total)

    def _calculate_batch_size(self, items: List[Any]) -> int:
        """Calculate optimal batch size."""
        if not self.memory_aware:
            return self.default_batch_size

        # Check if items are numpy arrays
        if items and isinstance(items[0], np.ndarray):
            sample = items[0]
            image_size = sample.shape[:2]

            return self.memory_manager.optimize_batch_size(
                self.default_batch_size,
                image_size=image_size,
                channels=sample.shape[2] if len(sample.shape) > 2 else 3,
            )

        return self._current_batch_size

    def set_batch_size(self, size: int) -> None:
        """Set the current batch size."""
        self._current_batch_size = min(size, self.max_batch_size)

        logger.debug(f"Batch size set to {self._current_batch_size}")


def process_images_in_batches(
    images: List[np.ndarray],
    process_fn: Callable[[np.ndarray], Any],
    batch_size: int = 4,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[Any]:
    """
    Convenience function to process images in batches.

    Args:
        images: List of images
        process_fn: Function to process a single image
        batch_size: Batch size
        progress_callback: Progress callback

    Returns:
        List of results
    """
    processor = BatchProcessor(default_batch_size=batch_size)

    def batch_process_fn(batch: List[np.ndarray]) -> List[Any]:
        return [process_fn(img) for img in batch]

    return processor.process_batch(images, batch_process_fn, progress_callback)

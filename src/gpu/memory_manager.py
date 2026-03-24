"""
GPU memory management utilities.
"""

import gc
from typing import Optional
import numpy as np
from loguru import logger


class GPUMemoryManager:
    """
    Manages GPU memory usage and optimization.

    Features:
    - Memory usage monitoring
    - Automatic garbage collection
    - Batch size optimization
    """

    def __init__(
        self,
        max_memory_percent: float = 80.0,
        min_free_percent: float = 20.0,
    ):
        """
        Initialize memory manager.

        Args:
            max_memory_percent: Maximum memory usage percentage
            min_free_percent: Minimum free memory percentage to trigger cleanup
        """
        self.max_memory_percent = max_memory_percent
        self.min_free_percent = min_free_percent

        # Track allocated arrays
        self._tracked_arrays: list = []

    def track_array(self, array: np.ndarray) -> None:
        """Track a numpy array for memory management."""
        self._tracked_arrays.append(id(array))

    def release_array(self, array: np.ndarray) -> None:
        """Release a tracked array."""
        array_id = id(array)
        if array_id in self._tracked_arrays:
            self._tracked_arrays.remove(array_id)

    def get_memory_usage(self) -> dict:
        """
        Get current memory usage statistics.

        Returns:
            Dictionary with memory statistics
        """
        # Get numpy memory info
        numpy_arrays = [a for a in gc.get_objects() if isinstance(a, np.ndarray)]

        total_memory = sum(a.nbytes for a in numpy_arrays)
        num_arrays = len(numpy_arrays)

        return {
            "total_memory_mb": total_memory / (1024 * 1024),
            "num_arrays": num_arrays,
            "tracked_arrays": len(self._tracked_arrays),
        }

    def check_memory_pressure(self) -> bool:
        """
        Check if memory usage is high.

        Returns:
            True if memory usage exceeds threshold
        """
        stats = self.get_memory_usage()
        # Simple heuristic based on array count
        return stats["num_arrays"] > 100

    def optimize_batch_size(
        self,
        requested_batch_size: int,
        image_size: tuple = (int, int),
        channels: int = 3,
        dtype_size: int = 4,
    ) -> int:
        """
        Calculate optimal batch size based on available memory.

        Args:
            requested_batch_size: Desired batch size
            image_size: (height, width) of images
            channels: Number of channels
            dtype_size: Size of data type in bytes

        Returns:
            Optimal batch size
        """
        # Calculate memory per image
        h, w = image_size
        bytes_per_image = h * w * channels * dtype_size

        # Estimate available memory (conservative)
        # Assume 2GB available for batching
        available_memory = 2 * 1024 * 1024 * 1024
        # Use only 50% of available memory
        usable_memory = available_memory * 0.5

        max_batch = int(usable_memory / bytes_per_image)

        # Return minimum of requested and max
        return min(requested_batch_size, max_batch)

    def cleanup(self, force: bool = False) -> None:
        """
        Perform memory cleanup.

        Args:
            force: Force aggressive cleanup
        """
        # Clear tracked arrays
        self._tracked_arrays.clear()

        # Run garbage collection
        if force:
            gc.collect()
        else:
            # Lightweight collection
            gc.collect(0)

        logger.debug("Memory cleanup performed")

    def aggressive_cleanup(self) -> None:
        """Perform aggressive memory cleanup."""
        # Multiple GC passes
        gc.collect()
        gc.collect()
        gc.collect()

        logger.info("Aggressive memory cleanup performed")


# Singleton instance
_memory_manager: Optional[GPUMemoryManager] = None


def get_memory_manager() -> GPUMemoryManager:
    """Get or create the global memory manager."""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = GPUMemoryManager()
    return _memory_manager

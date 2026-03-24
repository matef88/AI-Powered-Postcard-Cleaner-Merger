"""
Custom exceptions for the Postcard Cleaner application.
"""


class PostcardCleanerError(Exception):
    """Base exception for all Postcard Cleaner errors."""
    pass


class ConfigurationError(PostcardCleanerError):
    """Raised when there's a configuration error."""
    pass


class ModelLoadError(PostcardCleanerError):
    """Raised when a model fails to load."""

    def __init__(self, model_name: str, reason: str):
        self.model_name = model_name
        self.reason = reason
        super().__init__(f"Failed to load model '{model_name}': {reason}")


class ProcessingError(PostcardCleanerError):
    """Raised when image processing fails."""

    def __init__(self, image_path: str, stage: str, reason: str):
        self.image_path = image_path
        self.stage = stage
        self.reason = reason
        super().__init__(f"Processing failed for '{image_path}' at {stage}: {reason}")


class GPUError(PostcardCleanerError):
    """Raised when GPU operations fail."""
    pass


class OutOfMemoryError(GPUError):
    """Raised when GPU runs out of memory."""

    def __init__(self, operation: str, suggested_batch_size: int = None):
        self.operation = operation
        self.suggested_batch_size = suggested_batch_size
        msg = f"GPU out of memory during {operation}"
        if suggested_batch_size:
            msg += f". Try reducing batch size to {suggested_batch_size}"
        super().__init__(msg)


class DetectionError(ProcessingError):
    """Raised when postcard detection fails."""

    def __init__(self, image_path: str, reason: str):
        super().__init__(image_path, "detection", reason)


class OCRError(ProcessingError):
    """Raised when OCR fails."""

    def __init__(self, image_path: str, reason: str):
        super().__init__(image_path, "ocr", reason)


class InpaintingError(ProcessingError):
    """Raised when inpainting fails."""

    def __init__(self, image_path: str, reason: str):
        super().__init__(image_path, "inpainting", reason)


class ValidationError(PostcardCleanerError):
    """Raised when input validation fails."""
    pass

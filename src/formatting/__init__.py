"""
Formatting Module

Presentation formatting and image processing for postcards.
"""

from src.formatting.extractor import PostcardExtractor
from src.formatting.merger import ImageMerger
from src.formatting.margins import MarginConfig, MarginStyle

__all__ = [
    "PostcardExtractor",
    "ImageMerger",
    "MarginConfig",
    "MarginStyle",
]

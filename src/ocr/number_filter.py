"""
Number Filter

Filters and validates recognized numbers.
"""

import re
from typing import List, Optional
from loguru import logger

from src.core.config import Config
from src.ocr.models import RecognizedNumber


class NumberFilter:
    """
    Filters and validates recognized numbers.
    
    Features:
    - Remove invalid numbers
    - Filter by type (pencil, pen, printed)
    - Validate number ranges
    - Remove duplicates
    """
    
    def __init__(self, config: Config):
        """
        Initialize number filter.
        
        Args:
            config: Application configuration
        """
        self.config = config
        
        # Configuration
        self.min_value = config.get("ocr.min_value", 1)
        self.max_value = config.get("ocr.max_value", 9999)
        self.min_confidence = config.get("ocr.min_confidence", 0.5)
        self.remove_duplicates = config.get("ocr.remove_duplicates", True)
        
        # Types to include
        self.include_types = config.get(
            "ocr.include_types",
            ["pencil", "pen", "printed"]
        )

    def filter(
        self,
        numbers: List[RecognizedNumber],
    ) -> List[RecognizedNumber]:
        """
        Filter list of recognized numbers.
        
        Args:
            numbers: List of recognized numbers
            
        Returns:
            Filtered list of numbers
        """
        filtered = []
        
        for number in numbers:
            # Apply all filters
            if not self._passes_filters(number):
                continue
            
            filtered.append(number)
        
        # Remove duplicates if enabled
        if self.remove_duplicates:
            filtered = self._remove_duplicates(filtered)
        
        return filtered

    def _passes_filters(self, number: RecognizedNumber) -> bool:
        """
        Check if number passes all filters.
        
        Args:
            number: Number to check
            
        Returns:
            True if number passes all filters
        """
        # Check confidence
        if number.confidence < self.min_confidence:
            number.is_valid = False
            number.validation_message = "Confidence too low"
            return False
        
        # Check type
        if number.number_type not in self.include_types:
            number.is_valid = False
            number.validation_message = f"Type '{number.number_type}' excluded"
            return False
        
        # Check value range if value exists
        if number.value:
            try:
                value = int(number.value)
                
                if value < self.min_value or value > self.max_value:
                    number.is_valid = False
                    number.validation_message = f"Value {value} out of range"
                    return False
                    
            except ValueError:
                number.is_valid = False
                number.validation_message = "Invalid number format"
                return False
        
        number.is_valid = True
        return True

    def _remove_duplicates(
        self,
        numbers: List[RecognizedNumber],
    ) -> List[RecognizedNumber]:
        """
        Remove duplicate numbers.
        
        Args:
            numbers: List of numbers
            
        Returns:
            List with duplicates removed
        """
        seen = set()
        unique = []
        
        for number in numbers:
            # Create key based on value and approximate position
            key = (
                number.value,
                int(number.bbox.x / 10) if number.bbox else 0,
                int(number.bbox.y / 10) if number.bbox else 0,
            )
            
            if key not in seen:
                seen.add(key)
                unique.append(number)
        
        return unique

    def validate_sequence(
        self,
        numbers: List[RecognizedNumber],
    ) -> tuple[bool, List[int]]:
        """
        Validate if numbers form a valid sequence.
        
        Args:
            numbers: List of numbers
            
        Returns:
            Tuple of (is_valid, missing_values)
        """
        if not numbers:
            return True, []
        
        # Extract values
        values = []
        for number in numbers:
            try:
                values.append(int(number.value))
            except (ValueError, AttributeError):
                continue
        
        if not values:
            return True, []
        
        # Sort values
        values.sort()
        
        # Check for gaps
        missing = []
        for i in range(len(values) - 1):
            gap = values[i + 1] - values[i]
            
            if gap > 1:
                # Add missing values
                for v in range(values[i] + 1, values[i + 1]):
                    missing.append(v)
        
        # Sequence is valid if no large gaps
        is_valid = all(
            values[i + 1] - values[i] <= 2
            for i in range(len(values) - 1)
        )
        
        return is_valid, missing

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"NumberFilter("
            f"range=({self.min_value}-{self.max_value}), "
            f"confidence={self.min_confidence})"
        )

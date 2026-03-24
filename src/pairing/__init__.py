"""
Pairing Module

Intelligent front/back postcard pairing using computer vision and
Hungarian matching algorithm.
"""

from src.pairing.matcher import PostcardMatcher
from src.pairing.scorer import PairingScorer
from src.pairing.models import PairMatch, PairingResult

__all__ = [
    "PostcardMatcher",
    "PairingScorer",
    "PairMatch",
    "PairingResult",
]

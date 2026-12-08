"""Triarche — the Tripartite Architecture for AGI, as a minimal
executable system (toy model).

AI-1 Cognitive Stream Generator, AI-2 Metacognitive Memory and
Insight Engine, AI-3 Executive Cognitive Controller deciding by the
Volitional Index (Kowalski 2026, SSRN 6651379, 7248922).
"""

from .executive import Executive
from .generator import Generator, direction_generator
from .loop import Tick, Triarche
from .memory import Memory
from .volitional import (
    ACT,
    COUNTERACT,
    STOP,
    Coefficients,
    DecisionState,
    Evidence,
    VolitionalDecider,
)

__version__ = "0.1.0"

__all__ = [
    "ACT",
    "STOP",
    "COUNTERACT",
    "Coefficients",
    "DecisionState",
    "Evidence",
    "Executive",
    "Generator",
    "Memory",
    "Tick",
    "Triarche",
    "VolitionalDecider",
    "direction_generator",
    "__version__",
]

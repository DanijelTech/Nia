"""The closed research loop and active falsification."""
from .falsification import Counterexample, FalsificationReport, falsify, falsify_against_data
from .loop import ResearchLoop, ResearchResult, ResearchStep

__all__ = [
    "Counterexample", "FalsificationReport", "falsify", "falsify_against_data",
    "ResearchLoop", "ResearchResult", "ResearchStep",
]

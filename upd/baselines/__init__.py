"""Baseline methods (design §5.1). Every method exposes ``answer(example) -> Prediction``."""

from .methods import (  # noqa: F401
    ChainOfAgents,
    ExternalMethod,
    FreeFormDecomposition,
    FullContext,
    LeastToMost,
    RAG,
)

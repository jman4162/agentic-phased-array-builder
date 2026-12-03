"""Annotated parameter types shared by the pattern and plot tools.

Bounds and allowed values here reach the LLM in each tool's input schema,
and the MCP layer rejects calls that violate them. This module imports no
tool module, so any tool module can use it.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from apab.core.schemas import TaperName

# Largest size validated against array theory; pattern tools take ~15 s at
# 64 x 64 and their cost grows as the fourth power of elements per axis.
MAX_ELEMENTS_PER_AXIS = 64

NElemX = Annotated[
    int, Field(ge=1, le=MAX_ELEMENTS_PER_AXIS, description="Number of elements in x")
]
NElemY = Annotated[
    int, Field(ge=1, le=MAX_ELEMENTS_PER_AXIS, description="Number of elements in y")
]
SpacingX = Annotated[float, Field(gt=0, description="Element spacing in x (metres)")]
SpacingY = Annotated[float, Field(gt=0, description="Element spacing in y (metres)")]
FreqHz = Annotated[float, Field(gt=0, description="Operating frequency (Hz)")]
Theta0 = Annotated[float, Field(ge=0, lt=90, description="Steering theta off broadside (deg)")]
Phi0 = Annotated[float, Field(ge=-360, le=360, description="Steering phi (deg)")]
Taper = Annotated[TaperName, Field(description="Amplitude taper (Taylor/Chebyshev: -30 dB)")]

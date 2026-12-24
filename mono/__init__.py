"""Single-snapshot spike localization experiments."""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from .core.model import FourierSpikeModel

__all__ = ["FourierSpikeModel"]
__version__ = "1.0.0"

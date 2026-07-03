"""NV model family: per-model Hamiltonians, Lindbladians and mesolve drivers.

Split into one module per model (`magaletti`, `nohf`, `duarte`, `doherty`) plus the
shared `_base`; everything is re-exported here so existing imports
(``from core.models import dynamics_no, B0, ...``) keep working unchanged.

Model map: 1 = Magaletti (7-level, optional isotropic HF), 2 = Duarte (anisotropic HF),
3 = Doherty (isotropic HF). `nohf` holds the bare 7-level NV shared by models 2 & 3.

UNITS CONVENTION: the Hamiltonians carry the linear-frequency constants (MHz) directly,
while QuTiP propagates ``exp(-iHt)`` (angular units). Resonance conditions self-cancel, but
free-precession phases evolve a factor 2*pi slower than physical — a detuning ``delta`` (in
constant units) oscillates at ``delta/2pi`` MHz on the us time axis. Lindblad rates are
linear (us^-1) and correct as written. Use :mod:`core.protocols.analysis` for conversions;
full discussion in ``wiki/units-and-conventions.md`` and the README.
"""
# ruff: noqa: F403

from ._base import *
from .doherty import *
from .duarte import *
from .magaletti import *
from .nohf import *

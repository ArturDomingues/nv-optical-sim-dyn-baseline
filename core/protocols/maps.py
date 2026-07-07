"""Map-backend selection for the protocol sweeps.

QuTiP ships four interchangeable map functions — ``serial_map`` (plain loop),
``parallel_map`` (multiprocessing), ``loky_pmap`` (loky worker pool) and ``mpi_pmap``
(MPI; needs the optional ``mpi4py``) — all with the same call signature. Which one is
fastest is platform-dependent (fork vs spawn vs MPI setup), so every sweep in this package
takes a ``pmap`` argument naming the backend, to be chosen **after running the Tutorial 2
benchmark** (section 2 times all four on the target machine).

Every sweep also takes a ``num_cpus`` argument, forwarded as ``map_kw={"num_cpus": ...}``
(``None`` = QuTiP's default, all cores). Fewer workers lower the peak memory — on Linux
each forked worker inherits the parent heap — so if a sweep gets OOM-killed (kernel dies;
``journalctl -k | grep -i oom``), set ``num_cpus`` below the core count.
"""

from __future__ import annotations

from typing import Callable

import qutip as qt

MAP_BACKENDS = ("serial_map", "parallel_map", "loky_pmap", "mpi_pmap")

DEFAULT_MAP = "loky_pmap"  # the dissertation's choice


def resolve_map(pmap: str) -> Callable:
    """Return the QuTiP map function named ``pmap``.

    ``pmap`` must be one of :data:`MAP_BACKENDS`. ``mpi_pmap`` additionally requires the
    optional ``mpi4py`` dependency — that error surfaces at call time with QuTiP's own
    message. Run the Tutorial 2 benchmark (section 2) to pick the fastest backend for your
    machine.
    """
    if pmap not in MAP_BACKENDS:
        raise ValueError(f"unknown map backend {pmap!r}; choose one of {MAP_BACKENDS} "
                         "(run the Tutorial 2 benchmark, section 2, to pick)")
    mapper = getattr(qt, pmap, None)
    if mapper is None:
        raise ValueError(f"this qutip build does not provide {pmap!r}")
    return mapper

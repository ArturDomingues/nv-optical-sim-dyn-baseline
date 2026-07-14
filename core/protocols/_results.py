"""Retention of the mesolve Results produced inside the parallel sweep workers.

The per-point workers evolve with ``store_states=True``, so each point materializes
thousands of density matrices. Shipping those ``Result`` objects back through the map
backend's pickle boundary and accumulating them in the parent dominates a sweep's memory
footprint (~10-100x the populations arrays) — a dense Doherty sweep can hold several GB
of states the caller never reads. Every sweep therefore takes a ``keep_results`` argument,
resolved here **inside the worker** so dropped or spilled states never cross the boundary:

- ``True``  — return the ``Result`` objects in RAM (backward-compatible default);
- ``False`` — drop them in the worker (the sweep's ``results`` slot is ``None``);
- a directory path (``str``) — save each point's states to ``<dir>/<stem>.npy`` and return
  the file path instead. Load lazily with ``np.load(path, mmap_mode="r")``: a complex
  ``(T, d, d)`` array aligned with the point's returned ``times`` (segments concatenated in
  sequence order), e.g. ``np.einsum("tij,ji->t", states, op.full())`` for the expectation
  of a new operator ``op``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def store_states(results, keep_results: bool | str, stem: str):
    """Resolve a worker's ``keep_results`` mode for one sweep point.

    ``results`` is a single mesolve ``Result`` or a sequence of per-segment Results.
    Returns the Results unchanged (``True``), ``None`` (``False``), or the path of the
    ``.npy`` file the stacked states were saved to (directory-path mode; the directory is
    created if missing, and an existing ``<stem>.npy`` is overwritten).
    """
    if keep_results is True:
        return results
    if keep_results is False:
        return None
    out_dir = Path(keep_results)
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = results if isinstance(results, (list, tuple, np.ndarray)) else [results]
    states = np.concatenate([np.stack([s.full() for s in r.states]) for r in segments])
    path = out_dir / f"{stem}.npy"
    np.save(path, states)
    return str(path)

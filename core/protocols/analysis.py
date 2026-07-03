"""Expected coherence-signal frequencies from the model Hamiltonians.

Owns the package's frequency-observation rule (see the README section "Units convention"): the
model Hamiltonians carry linear-frequency constants (MHz) where QuTiP expects angular
frequencies (rad/us), so a drive-transition detuning of ``delta`` (in constant units)
appears in the simulated time-domain signal at ``delta / 2pi`` MHz. The helpers here
predict Ramsey fringe frequencies from the ground-state eigenvalues and convert fitted
fringe frequencies back to physical detunings/fields, so no caller re-derives the factor.

References: Ramsey, Phys. Rev. 78, 695 (1950) — fringe at the drive-transition detuning;
Krantz et al., Appl. Phys. Rev. 6, 021318 (2019), Eq. (44); Barry et al., Rev. Mod. Phys.
92, 015004 (2020), Secs. I.D-E.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..models import ID_N15, MU_E, SX_GS, B0, H_doh_hf, H_dua_hf, H_no

# Static (drive-off) Hamiltonian per model label and whether it carries the N-15 nucleus.
# The Duarte hyperfine phase phi_h rotates the nuclear frame and does not move eigenvalues.
_STATIC_HAMILTONIANS: dict[str, tuple[Callable, bool]] = {
    "no-HF": (lambda b: H_no(b, 0.0)[0], False),
    "Doherty": (lambda b: H_doh_hf(b, 0.0)[0], True),
    "Duarte": (lambda b: H_dua_hf(b, 0.0, 0.0)[0], True),
}

# Ground-triplet basis order inside the full Hilbert space is (|0>, |+1>, |-1>) at indices
# 0..2 (x N-15 -> 0..5); the m_s = 0 sub-block is the first 1 (or 2) of those.
_GS_DIM = {False: 3, True: 6}
_MS0_DIM = {False: 1, True: 2}


def expected_fringes(model_label: str, field: float, drive: float, *,
                     theta: float = 0.0, phi: float = 0.0,
                     weight_thresh: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Predicted Ramsey fringe frequencies (MHz, observable convention) for one model.

    Diagonalizes the model's static ground-state Hamiltonian at ``field`` (G, orientation
    ``theta``/``phi`` in rad), finds the MW-allowed transitions out of the m_s = 0 manifold
    weighted by the drive matrix element ``|<j|Sx|i>|^2``, and returns each transition's
    fringe frequency ``|E_j - E_i - drive| / 2pi`` together with its weight.

    Parameters
    ----------
    model_label : str
        One of ``"no-HF"``, ``"Doherty"``, ``"Duarte"``.
    field : float
        Magnetic-field magnitude (G).
    drive : float
        MW drive frequency in constant units (e.g. ``D_GS - MU_E*field`` when retracked,
        ``D_GS`` when fixed).
    weight_thresh : float
        Discard transitions whose drive weight is below this fraction of the strongest one.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(freqs, weights)`` sorted by descending weight. ``freqs`` are directly comparable
        to a fringe frequency fitted/FFT-read from the simulated signal (MHz on the us
        axis); ``weights`` are normalized to the strongest transition.
    """
    if model_label not in _STATIC_HAMILTONIANS:
        raise ValueError(f"unknown model label {model_label!r}; "
                         f"expected one of {sorted(_STATIC_HAMILTONIANS)}")
    h_func, has_hf = _STATIC_HAMILTONIANS[model_label]
    n_gs, n_ms0 = _GS_DIM[has_hf], _MS0_DIM[has_hf]

    h_full = np.asarray(h_func(B0(field, phi, theta)).full())
    h_gs = h_full[:n_gs, :n_gs]
    evals, evecs = np.linalg.eigh(h_gs)

    sx = SX_GS & ID_N15 if has_hf else SX_GS
    sx_gs = np.asarray(sx.full())[:n_gs, :n_gs]
    sx_eig = evecs.conj().T @ sx_gs @ evecs  # drive operator in the eigenbasis

    # eigenstates dominated by the bare m_s = 0 sub-block are the "start" states of the
    # Ramsey sequence (laser initialization polarizes into m_s = 0)
    ms0_weight = np.sum(np.abs(evecs[:n_ms0, :]) ** 2, axis=0)
    start = [i for i in range(n_gs) if ms0_weight[i] > 0.5]

    freqs, weights = [], []
    for i in start:
        for j in range(n_gs):
            if j in start:
                continue
            w = float(np.abs(sx_eig[j, i]) ** 2)
            if w <= 0.0:
                continue
            freqs.append(abs(evals[j] - evals[i] - drive) / (2 * np.pi))
            weights.append(w)
    if not freqs:
        return np.array([]), np.array([])
    freqs = np.asarray(freqs)
    weights = np.asarray(weights)
    weights = weights / weights.max()
    keep = weights >= weight_thresh
    order = np.argsort(weights[keep])[::-1]
    return freqs[keep][order], weights[keep][order]


def fringe_from_detuning(delta: float) -> float:
    """Observable fringe frequency (MHz on the us axis) of a physical detuning ``delta``
    expressed in constant units (MHz) — i.e. ``delta / 2pi``."""
    return delta / (2 * np.pi)


def detuning_from_fringe(f_fringe: float) -> float:
    """Physical detuning (constant units, MHz) behind an observed fringe frequency
    ``f_fringe`` (MHz on the us axis) — i.e. ``2pi * f_fringe``."""
    return 2 * np.pi * f_fringe


def field_from_fringe(f_field: float, f_zero: float = 0.0) -> float:
    """Magnetic field (G) inferred from fixed-drive Ramsey fringe frequencies.

    With the drive fixed (not retracked), the detuning of the addressed transition grows as
    ``MU_E * B``, so ``B = 2pi * (f(B) - f(0)) / MU_E`` where the fringe frequencies are the
    fitted/FFT values in MHz on the us axis. ``f_zero`` is the zero-field fringe (0 for the
    no-HF model driven at ``D_GS``).
    """
    return detuning_from_fringe(f_field - f_zero) / MU_E

"""Coherence protocols: Ramsey and Hahn spin echo (single sequence + parallel sweep).

Sequences follow the textbook forms (Ramsey, Phys. Rev. 78, 695 (1950); Hahn, Phys. Rev. 80,
580 (1950); Barry et al., Rev. Mod. Phys. 92, 015004 (2020), Sec. I.D-E):

- Ramsey:    Laser -> Free(t_wait) -> pi/2 -> Free(free_time) -> pi/2 -> Laser(readout)
- Spin echo: Laser -> Free(t_wait) -> pi/2 -> Free(t/2) -> pi -> Free(t/2) -> pi/2 -> Laser

Pulse durations come from the angular Rabi frequency ``om_r`` (rad/us): ``t_pi = pi/om_r``.
For how fringe frequencies in the returned signals relate to physical detunings, see
:mod:`core.protocols.analysis` and the README section "Units convention".

Provenance: neither protocol appears in the dissertation. The Ramsey simulation was already
written and run by the author while the dissertation was being finalized (there was no time to
analyze and include it); the spin echo was planned by the author and its implementation was
organized with AI assistance for this repository. The analysis for both lives in Tutorials 6-7
and ``examples/protocol_runs`` (see the README "AI Use Disclaimer" for scope of validation).
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np
import qutip as qt

from ..models import B
from ._defaults import default_drive, default_pump_rate, default_rabi, ramsey_pump_rate
from ._results import store_states
from .maps import DEFAULT_MAP, resolve_map


def ramsey(
    free_time: float, t_prepare: float, t_wait: float, t_readout: float,
    model: Callable, init_state: qt.Qobj, exp_ops: list,
    b: np.ndarray = B, om_r: float = default_rabi, w_p: float = default_pump_rate,
    om: float = default_drive, keep_results: bool | str = True,
):
    """One Ramsey sequence at interrogation time ``free_time``.

    Parameters
    ----------
    free_time : float
        Free-precession (interrogation) time between the two pi/2 pulses (us).
    t_prepare, t_wait, t_readout : float
        Initialization-laser, pre-pulse free-evolution and readout-laser durations (us).
    model : Callable
        A ``dynamics_*`` driver from :mod:`core.models` (keyword API
        ``model(duration, state, b=, om_r=, om=, w_p=, ti=, mode=, progress_bar=)``).
    init_state : qt.Qobj
        Initial density matrix / ket in the model's Hilbert space.
    exp_ops : list
        Measurement operators; indices 3..5 must project onto the excited-state triplet
        (the PL signal sums their populations during readout).
    b : np.ndarray
        Magnetic-field vector (G), e.g. from :func:`core.utils.B0`.
    om_r : float
        Angular Rabi frequency (rad/us); sets ``t_pi/2 = pi/(2*om_r)``.
    w_p : float
        Laser pump rate for preparation (readout uses the elevated ``ramsey_pump_rate``).
    om : float
        MW drive frequency (constant units; see the module docstring).
    keep_results : bool | str
        Retention mode for the segment Results: ``True`` = in RAM (default), ``False`` =
        dropped (``results`` is ``None``), directory path = states saved to ``.npy`` and
        the path returned instead — see :mod:`core.protocols._results`.

    Returns
    -------
    tuple
        ``(free_time, pl_signal, times, populations, results)`` where ``pl_signal`` is the
        readout-integrated excited-state population and ``populations`` has shape
        ``(len(exp_ops), n_times)``.
    """
    if free_time < 0:
        raise ValueError(f"free_time must be >= 0, got {free_time}")
    if om_r <= 0:
        raise ValueError(f"om_r must be > 0 (sets the pulse durations), got {om_r}")
    if len(exp_ops) < 6:
        raise ValueError("exp_ops must contain at least 6 operators "
                         "(indices 3..5 are the excited-state projectors)")
    segment_results = np.array([])
    ti = 0.0
    tf, result = model(t_prepare, init_state, b=b, om_r=om_r, om=om, w_p=w_p,
                       ti=ti, mode="Laser", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    tf, result = model(t_wait, state, b=b, om_r=om_r, om=om, w_p=w_p,
                       ti=tf, mode="Free", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    t_pi_half = 0.5 * np.pi / om_r
    tf, result = model(t_pi_half, state, b=b, om_r=om_r, om=om, w_p=w_p,
                       ti=tf, mode="MW", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    tf, result = model(free_time, state, b=b, om_r=om_r, om=om, w_p=w_p,
                       ti=tf, mode="Free", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    tf, result = model(t_pi_half, state, b=b, om_r=om_r, om=om, w_p=w_p,
                       ti=tf, mode="MW", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    tf, result = model(t_readout, state, b=b, om_r=om_r, om=om, w_p=ramsey_pump_rate,
                       ti=tf, mode="Laser", progress_bar="OFF")
    segment_results = np.append(segment_results, result)

    populations = np.array(
        [np.concatenate([qt.expect(op, res.states) for res in segment_results]) for op in exp_ops]
    )
    pl_signal = np.sum(qt.expect(exp_ops[3] + exp_ops[4] + exp_ops[5], result.states))
    times = np.concatenate([res.times for res in segment_results])
    payload = store_states(segment_results, keep_results, f"ramsey_t{free_time:.6f}")
    return free_time, pl_signal, times, populations, payload


def ramsey_sweep(t_prepare: float, t_wait: float, free_times: np.ndarray, t_readout: float,
                 model: Callable, init_state: qt.Qobj, exp_ops: list,
                 b: np.ndarray, om_r: float, w_p: float, om: float,
                 pmap: str = DEFAULT_MAP, num_cpus: int | None = None,
                 keep_results: bool | str = True):
    """Ramsey over the interrogation-time sweep ``free_times``.

    ``pmap`` names the QuTiP map backend used for the sweep — one of ``serial_map``,
    ``parallel_map``, ``loky_pmap`` (default; the dissertation's choice) or ``mpi_pmap``.
    The fastest backend is platform-dependent: run the Tutorial 2 benchmark (section 2) on
    the target machine and choose accordingly. ``num_cpus`` caps the worker count
    (``None`` = all cores); lower it if the sweep gets OOM-killed. Same parameters and
    per-point return values as :func:`ramsey`; the sweep returns stacked arrays
    ``(free_times, pl_signal, times, populations, results)`` where the last three are
    object arrays (per-point time grids are ragged across the dynamics t_bins switch).
    ``keep_results`` controls the ``results`` element — the stored states dominate the
    sweep's memory footprint, so pass ``False`` (drops them in the workers; ``results`` is
    ``None``) or a directory path (spills per-point ``.npy`` state stacks) when the sweep
    is large; see :mod:`core.protocols._results`.
    """
    if len(free_times) == 0:
        raise ValueError("free_times must not be empty")
    run_single = partial(
        ramsey, t_prepare=t_prepare, t_wait=t_wait, t_readout=t_readout,
        model=model, init_state=init_state, exp_ops=exp_ops, b=b, om_r=om_r, w_p=w_p, om=om,
        keep_results=keep_results,
    )
    outs = resolve_map(pmap)(run_single, free_times, progress_bar="tqdm",
                             map_kw={"fail_fast": True,
                                     "num_cpus": num_cpus})  # type: ignore
    free_times_out = np.array([item[0] for item in outs])  # type: ignore
    pl_signal = np.array([item[1] for item in outs])       # type: ignore
    # Pre-allocate + fill: per-sequence times (1-D) and populations (2-D (8, T)) are ragged when
    # the swept free time crosses the dynamics_* t_bins switch at dt=5 us (1000 -> 5000 points);
    # np.array(..., dtype=object) mis-broadcasts the 2-D case, so fill an object array by hand.
    n = len(outs)
    times = np.empty(n, dtype=object)
    populations = np.empty(n, dtype=object)
    results = None if keep_results is False else np.empty(n, dtype=object)
    for i, item in enumerate(outs):  # type: ignore
        times[i], populations[i] = item[2], item[3]
        if results is not None:
            results[i] = item[4]
    return free_times_out, pl_signal, times, populations, results


def spin_echo(
    echo_time: float, t_prepare: float, t_wait: float, t_readout: float,
    model: Callable, init_state: qt.Qobj, exp_ops: list,
    b: np.ndarray = B, om_r: float = default_rabi, w_p: float = default_pump_rate,
    om: float = default_drive, keep_results: bool | str = True,
):
    """One Hahn spin-echo sequence with total free evolution ``echo_time``.

    The central pi pulse splits the free evolution into two equal halves and refocuses
    dephasing from static detunings (Hahn 1950); see the README section "Analysis methods" and Tutorial 7 for what
    that implies under purely Markovian (Lindblad) dephasing. Parameters are as in
    :func:`ramsey`, with ``echo_time`` the *total* free-evolution time.

    Returns
    -------
    tuple
        ``(echo_time, pl_signal, times, populations, results)``, with ``results`` subject
        to ``keep_results`` as in :func:`ramsey`.
    """
    if echo_time < 0:
        raise ValueError(f"echo_time must be >= 0, got {echo_time}")
    if om_r <= 0:
        raise ValueError(f"om_r must be > 0 (sets the pulse durations), got {om_r}")
    if len(exp_ops) < 6:
        raise ValueError("exp_ops must contain at least 6 operators "
                         "(indices 3..5 are the excited-state projectors)")
    half = 0.5 * echo_time
    t_pi_half = 0.5 * np.pi / om_r
    t_pi = np.pi / om_r
    segments = [
        (t_prepare, "Laser", w_p),
        (t_wait, "Free", w_p),
        (t_pi_half, "MW", w_p),
        (half, "Free", w_p),
        (t_pi, "MW", w_p),
        (half, "Free", w_p),
        (t_pi_half, "MW", w_p),
        (t_readout, "Laser", ramsey_pump_rate),
    ]
    segment_results = np.array([])
    state = init_state
    ti = 0.0
    for duration, mode, pump in segments:
        tf, result = model(duration, state, b=b, om_r=om_r, om=om, w_p=pump,
                           ti=ti, mode=mode, progress_bar="OFF")
        segment_results = np.append(segment_results, result)
        state = result.states[-1]
        ti = tf
    populations = np.array(
        [np.concatenate([qt.expect(op, res.states) for res in segment_results]) for op in exp_ops]
    )
    pl_signal = np.sum(qt.expect(exp_ops[3] + exp_ops[4] + exp_ops[5], result.states))
    times = np.concatenate([res.times for res in segment_results])
    payload = store_states(segment_results, keep_results, f"spin_echo_t{echo_time:.6f}")
    return echo_time, pl_signal, times, populations, payload


def spin_echo_sweep(t_prepare: float, t_wait: float, echo_times: np.ndarray, t_readout: float,
                    model: Callable, init_state: qt.Qobj, exp_ops: list,
                    b: np.ndarray, om_r: float, w_p: float, om: float,
                    pmap: str = DEFAULT_MAP, num_cpus: int | None = None,
                    keep_results: bool | str = True):
    """Spin echo over the echo-time sweep ``echo_times``.

    Same conventions as :func:`ramsey_sweep`, including the ``pmap``/``num_cpus``/
    ``keep_results`` choices.
    """
    if len(echo_times) == 0:
        raise ValueError("echo_times must not be empty")
    run_single = partial(
        spin_echo, t_prepare=t_prepare, t_wait=t_wait, t_readout=t_readout,
        model=model, init_state=init_state, exp_ops=exp_ops, b=b, om_r=om_r, w_p=w_p, om=om,
        keep_results=keep_results,
    )
    outs = resolve_map(pmap)(run_single, echo_times, progress_bar="tqdm",
                             map_kw={"fail_fast": True,
                                     "num_cpus": num_cpus})  # type: ignore
    echo_out = np.array([item[0] for item in outs])     # type: ignore
    pl_signal = np.array([item[1] for item in outs])    # type: ignore
    # Pre-allocate + fill: per-sequence times (1-D) and populations (2-D (8, T)) are ragged when
    # the swept echo time crosses the dynamics_* t_bins switch at dt=5 us (1000 -> 5000 points).
    n = len(outs)
    times = np.empty(n, dtype=object)
    populations = np.empty(n, dtype=object)
    results = None if keep_results is False else np.empty(n, dtype=object)
    for i, item in enumerate(outs):  # type: ignore
        times[i], populations[i] = item[2], item[3]
        if results is not None:
            results[i] = item[4]
    return echo_out, pl_signal, times, populations, results

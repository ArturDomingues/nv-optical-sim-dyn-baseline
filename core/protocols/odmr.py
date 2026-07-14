"""ODMR protocols: the frequency sweep, CW-ODMR and pulsed ODMR (serial + parallel)."""

from __future__ import annotations

from functools import partial

import numpy as np
import qutip as qt
from tqdm.auto import tqdm

from ..models import A_GS, B, D_ES, D_GS, MU_E
from ._defaults import default_pump_rate, odmr_field, odmr_pump_factor, odmr_pump_rate, odmr_rabi
from ._results import store_states
from .maps import DEFAULT_MAP, resolve_map

MAX_SWEEP_POINTS = 300  # hard cap on the dense sweep size


def _cap_points(freqs: np.ndarray, must_keep: list[float]) -> np.ndarray:
    """Cap ``freqs`` at :data:`MAX_SWEEP_POINTS`, uniformly decimating but preserving ``must_keep``
    (the exact resonance / ES-window centers)."""
    freqs = np.unique(freqs)
    if freqs.size <= MAX_SWEEP_POINTS:
        return freqs
    keep = np.unique([f for f in must_keep if freqs.min() <= f <= freqs.max()])
    budget = max(2, MAX_SWEEP_POINTS - keep.size)
    idx = np.unique(np.linspace(0, freqs.size - 1, budget).astype(int))
    return np.unique(np.concatenate([freqs[idx], keep]))


def odmr_frequency_sweep(field: float = odmr_field, n_points: int | None = None,
                         pulsed: bool = False, es_windows: bool = False) -> np.ndarray:
    """MW frequency array for an ODMR sweep (centered on ``D_GS ± MU_E*field``).

    ``n_points=None`` reproduces the masters multi-segment sweep (dense around the two
    Zeeman-split resonances + their hyperfine windows). An integer ``n_points`` returns a
    coarse sweep over the same range with the two resonances guaranteed present (useful for
    quick runs).

    ``pulsed=True`` adds extra detail in the branch wings (outside the CW half-width and inside the
    CW full-width), where the pulsed lineshape departs from the CW one. ``es_windows=True`` adds a
    dense ±30 MHz window at 1 MHz spacing around each positive excited-state resonance
    ``D_ES ± MU_E*field`` that falls inside the sweep span (the ES dips that appear at 506 G and
    1025 G in CW). The final array is capped at :data:`MAX_SWEEP_POINTS` points.
    """
    res_low = D_GS - MU_E * field   # m_s = 0 -> -1 transition
    res_high = D_GS + MU_E * field  # m_s = 0 -> +1 transition

    if n_points is not None:
        lo = res_low - MU_E * field * 0.4
        hi = res_high + MU_E * field * 0.4
        coarse = np.linspace(lo, hi, max(n_points - 2, 2))
        return np.unique(np.concatenate([coarse, [res_low, res_high]]))

    # Dense multi-segment sweep (original terse: wslhfl/wslhf/.../wshhfh).
    frac, n_hf, n_side = (2 / 5, 25, 10) if field < 500 else (1 / 5, 25, 20)
    if pulsed:
        n_side *= 2  # pulsed: denser branches (more detail across the CW full-width)
    edge = frac * field
    hf = 4 * A_GS[0]  # hyperfine half-window
    low_branch_lo = np.linspace(res_low - MU_E * field * frac, res_low - hf, 2 * n_side)
    low_hyperfine = np.linspace(res_low - hf, res_low + hf, n_hf)
    low_branch_hi = np.linspace(res_low + hf, res_low + MU_E * field * frac, 2 * n_side)
    middle = np.linspace(
        res_low + MU_E * field * frac + edge,
        res_high - MU_E * field * frac - edge,
        n_side + n_side // 2,
    )
    high_branch_lo = np.linspace(res_high - MU_E * field * frac, res_high - hf, 2 * n_side)
    high_hyperfine = np.linspace(res_high - hf, res_high + hf, n_hf)
    high_branch_hi = np.linspace(res_high + hf, res_high + MU_E * field * frac, 2 * n_side)
    segments = [low_branch_lo, low_hyperfine, low_branch_hi, middle,
                high_branch_lo, high_hyperfine, high_branch_hi]

    if pulsed and field > 0:
        wing = MU_E * field * 0.15  # extra detail just outside the CW half-width
        segments += [
            np.linspace(res_low - MU_E * field * frac - wing, res_low - MU_E * field * frac, n_side),
            np.linspace(res_low + MU_E * field * frac, res_low + MU_E * field * frac + wing, n_side),
            np.linspace(res_high - MU_E * field * frac - wing, res_high - MU_E * field * frac, n_side),
            np.linspace(res_high + MU_E * field * frac, res_high + MU_E * field * frac + wing, n_side),
        ]

    freqs = np.unique(np.hstack(segments))

    # ES resonance frequencies are |D_ES ± MU_E*field| (the lower branch can pass through zero and
    # re-emerge as a positive frequency, e.g. ~1450 MHz at 1025 G).
    es_centers = sorted({round(abs(D_ES - MU_E * field), 6), round(abs(D_ES + MU_E * field), 6)})
    if es_windows:
        for c in es_centers:
            if c > 1.0 and freqs.min() <= c <= freqs.max():
                freqs = np.concatenate([freqs, np.arange(c - 30.0, c + 30.0 + 1.0, 1.0)])

    must_keep = [res_low, res_high] + (es_centers if es_windows else [])
    return _cap_points(freqs, must_keep)


# --------------------------------------------------------------------------- #
# CW-ODMR (continuous MW + laser)
# --------------------------------------------------------------------------- #
def cw_odmr_serial(
    duration, mw_frequencies, model, init_state, exp_ops,
    b=B, om_r=odmr_rabi, w_p=odmr_pump_rate,
):
    """CW-ODMR, serial over the frequency sweep. Returns
    ``(mw_frequencies, pl_signal, times, populations, results)``."""
    results = np.array([])
    pl_signal = np.array([])
    for w in tqdm(mw_frequencies):
        _, result = model(
            duration, init_state, b=b, om_r=om_r, om=w,
            w_p=w_p / odmr_pump_factor, ti=0.0, mode="Laser-MW", progress_bar="OFF",
        )  # type: ignore
        results = np.append(results, result)
        pl = np.add(np.add(result.expect[3], result.expect[4]), result.expect[5])
        pl_signal = np.append(pl_signal, np.sum(pl))

    populations = np.array(
        [np.concatenate([qt.expect(op, res.states) for res in results], axis=0) for op in exp_ops]
    )
    times = results[0].times
    return mw_frequencies, pl_signal, times, populations, results


def _single_frequency_cw_odmr(w, model, duration, init_state, exp_ops, b, om_r, w_p,
                              keep_results):
    _, result = model(
        duration, init_state, b=b, om_r=om_r, om=w,
        w_p=w_p / odmr_pump_factor, ti=0.0, mode="Laser-MW", progress_bar="OFF",
    )
    # Populations and PL are computed here so the (much larger) Result states need not
    # cross the pickle boundary unless keep_results asks for them.
    populations = np.array([qt.expect(op, result.states) for op in exp_ops])
    pl = np.sum(populations[3] + populations[4] + populations[5])
    times = result.times
    payload = store_states(result, keep_results, f"cw_odmr_w{w:.6f}")
    return pl, times, populations, payload


def cw_odmr(
    duration, mw_frequencies, model, init_state, exp_ops,
    b=B, om_r=odmr_rabi, w_p=odmr_pump_rate, pmap: str = DEFAULT_MAP,
    num_cpus: int | None = None, keep_results: bool | str = True,
):
    """CW-ODMR over the frequency sweep.

    ``pmap`` names the QuTiP map backend (``serial_map``/``parallel_map``/``loky_pmap``/
    ``mpi_pmap``) — pick with the Tutorial 2 benchmark, section 2. ``num_cpus`` caps the
    worker count (``None`` = all cores); lower it if the sweep gets OOM-killed.
    ``keep_results`` controls the last returned element (the states dominate the sweep's
    memory footprint): ``True`` = full Results in RAM, ``False`` = ``None``, a directory
    path = per-point ``.npy`` state files — see :mod:`core.protocols._results`.
    """
    run_single = partial(
        _single_frequency_cw_odmr, model=model, duration=duration,
        init_state=init_state, exp_ops=exp_ops, b=b, om_r=om_r, w_p=w_p,
        keep_results=keep_results,
    )
    outs = list(resolve_map(pmap)(run_single, mw_frequencies, progress_bar="tqdm",
                                  map_kw={"fail_fast": True,
                                          "num_cpus": num_cpus}))  # type: ignore
    pl_signal = np.array([item[0] for item in outs])
    populations = np.array([item[2] for item in outs])
    times = outs[0][1]
    results = None if keep_results is False else [item[3] for item in outs]
    return mw_frequencies, pl_signal, times, populations, results


# --------------------------------------------------------------------------- #
# Pulsed ODMR: laser (t_prepare) -> free (t_wait) -> pi-pulse -> laser readout (t_readout)
# --------------------------------------------------------------------------- #
def pulsed_odmr_serial(
    t_prepare, t_wait, t_readout, mw_frequencies, model, init_state, exp_ops,
    b=B, om_r=odmr_rabi, w_p=default_pump_rate,
):
    """Pulsed ODMR, serial over the frequency sweep."""
    pl_signal = np.array([])
    times = None
    population_stack = None
    result_stack = None
    for w in tqdm(mw_frequencies):
        segment_results = np.array([])
        ti = 0.0
        tf, result = model(t_prepare, init_state, b=b, om_r=om_r, om=w, w_p=w_p,
                           ti=ti, mode="Laser", progress_bar="OFF")
        segment_results = np.append(segment_results, result)
        state = result.states[-1]
        tf, result = model(t_wait, state, b=b, om_r=om_r, om=w, w_p=w_p,
                           ti=tf, mode="Free", progress_bar="OFF")
        segment_results = np.append(segment_results, result)
        state = result.states[-1]
        t_pi = np.pi / om_r
        tf, result = model(t_pi, state, b=b, om_r=om_r, om=w, w_p=w_p,
                           ti=tf, mode="MW", progress_bar="OFF")
        segment_results = np.append(segment_results, result)
        state = result.states[-1]
        # Readout laser always pumps at odmr_pump_rate (matches the masters notebook).
        tf, result = model(t_readout, state, b=b, om_r=om_r, om=w, w_p=odmr_pump_rate,
                           ti=tf, mode="Laser", progress_bar="OFF")
        segment_results = np.append(segment_results, result)

        populations = np.array(
            [np.concatenate([qt.expect(op, res.states) for res in segment_results]) for op in exp_ops]
        )
        pl_signal = np.append(pl_signal, np.sum(populations[3] + populations[4] + populations[5]))
        segment_times = np.concatenate([res.times for res in segment_results])
        if times is None:
            times = np.array([segment_times])
            result_stack = np.array([segment_results])
            population_stack = np.array([populations])
        else:
            times = np.append(times, [segment_times], axis=0)
            result_stack = np.append(result_stack, [segment_results], axis=0)
            population_stack = np.append(population_stack, [populations], axis=0)
    return mw_frequencies, pl_signal, times, population_stack, result_stack


def _single_frequency_pulsed_odmr(w, t_prepare, t_wait, t_readout, model, init_state, exp_ops,
                                  b, om_r, w_p, keep_results):
    state = init_state
    segment_results = np.array([])
    ti = 0.0
    tf, result = model(t_prepare, state, b=b, om_r=om_r, om=w, w_p=w_p / odmr_pump_factor,
                       ti=ti, mode="Laser", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    tf, result = model(t_wait, state, b=b, om_r=om_r, om=w, w_p=w_p,
                       ti=tf, mode="Free", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    t_pi = np.pi / om_r
    tf, result = model(t_pi, state, b=b, om_r=om_r, om=w, w_p=w_p,
                       ti=tf, mode="MW", progress_bar="OFF")
    segment_results = np.append(segment_results, result)
    state = result.states[-1]
    # FIX: readout laser must pump at odmr_pump_rate (the masters serial version hardcodes it;
    # the previous parallel version wrongly reused the passed w_p).
    tf, result = model(t_readout, state, b=b, om_r=om_r, om=w, w_p=odmr_pump_rate,
                       ti=tf, mode="Laser", progress_bar="OFF")
    segment_results = np.append(segment_results, result)

    populations = np.array(
        [np.concatenate([qt.expect(op, res.states) for res in segment_results]) for op in exp_ops]
    )
    pl_signal = np.sum(qt.expect(exp_ops[3] + exp_ops[4] + exp_ops[5], result.states))
    segment_times = np.concatenate([res.times for res in segment_results])
    payload = store_states(segment_results, keep_results, f"pulsed_odmr_w{w:.6f}")
    return (w, pl_signal, segment_times, populations, payload)


def pulsed_odmr(
    t_prepare, t_wait, t_readout, mw_frequencies, model, init_state, exp_ops,
    b=B, om_r=odmr_rabi, w_p=odmr_pump_rate, pmap: str = DEFAULT_MAP,
    num_cpus: int | None = None, keep_results: bool | str = True,
):
    """Pulsed ODMR over the frequency sweep (``pmap``/``num_cpus``/``keep_results`` as in
    :func:`cw_odmr`; in directory-path mode a point's four segments are concatenated into
    one ``(T, d, d)`` state stack aligned with its ``times``)."""
    run_single = partial(
        _single_frequency_pulsed_odmr, t_prepare=t_prepare, t_wait=t_wait, t_readout=t_readout,
        model=model, init_state=init_state, exp_ops=exp_ops, b=b, om_r=om_r, w_p=w_p,
        keep_results=keep_results,
    )
    outs = resolve_map(pmap)(run_single, mw_frequencies, progress_bar="tqdm",
                             map_kw={"fail_fast": True,
                                     "num_cpus": num_cpus})  # type: ignore
    pl_signal = np.array([item[1] for item in outs])      # type: ignore
    # Pre-allocate + fill an object array (robust to ragged per-sequence times/populations; lengths
    # are uniform for a pure frequency sweep, but this matches the coherence-sweep helpers).
    n = len(outs)
    times = np.empty(n, dtype=object)
    populations = np.empty(n, dtype=object)
    results = None if keep_results is False else np.empty(n, dtype=object)
    for i, item in enumerate(outs):  # type: ignore
        times[i], populations[i] = item[2], item[3]
        if results is not None:
            results[i] = item[4]
    return mw_frequencies, pl_signal, times, populations, results

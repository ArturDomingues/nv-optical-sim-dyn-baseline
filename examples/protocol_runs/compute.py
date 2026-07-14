"""Compute functions: each runs a protocol sweep and returns a plain dict of arrays."""

from __future__ import annotations

import time
from functools import partial

import numpy as np
import qutip as qt
from tqdm.auto import tqdm

import core.plot_funcs as pf
from core import protocols as P
from core.models import (
    B0,
    D_ES,
    ID_N15,
    K_IND,
    K_S,
    N1,
    N2,
    N4,
    N5,
    N6,
    NC,
    H_doh_hf,
    H_no,
    L_doh_hf,
    L_no,
    dynamics_doh_hf,
    dynamics_no,
)
from core.utils import superposition_label

from ._infra import (
    MODELS,
    STATIC_HAMILTONIANS,
    SUBSPACE_INDICES,
    _energy_basis_labels,
    initial_state,
    measurement_operators,
)


def compute_energy_levels(fields: np.ndarray, model: str = "no-HF", theta: float = 0.0,
                          phi: float = 0.0, table_b: list[float] | None = None) -> dict:
    """GS/ES eigen-energies vs magnetic field for the chosen model, two-pass.

    Pass 1: GS and ES eigen-energies on the dense `fields` grid. Pass 2: eigen*states* at a
    few `table_b` (G) values, labeled as superpositions. Also returns zoom windows at the
    GS/ES level anti-crossings (GSLAC ~ D_GS/mu_e, ESLAC ~ D_ES/mu_e). no-HF = 7-level (3+3
    sub-manifolds); Doherty/Duarte = 14-level (6+6, NV(7) x N15(2)). `theta`/`phi` set the
    field orientation (radians) via B0.
    """
    has_hf = MODELS[model][1]
    idx = SUBSPACE_INDICES[has_hf]
    h_func = STATIC_HAMILTONIANS[model]
    gs_labels, es_labels = _energy_basis_labels(has_hf)

    # pass 1: eigen-energies
    energies_gs, energies_es = [], []
    for field in tqdm(fields, desc=f"energy levels [{model}]"):
        h = h_func(B0(field, phi, theta)).full()
        energies_gs.append(np.linalg.eigvalsh(h[np.ix_(idx["GS"], idx["GS"])]).real)
        energies_es.append(np.linalg.eigvalsh(h[np.ix_(idx["ES"], idx["ES"])]).real)

    # pass 2: eigen-states -> superposition labels at the table-row fields
    if table_b is None:
        table_b = [0.0, 100.0, 350.0, 510.0, round(P.D_GS / P.MU_E, 1), 1200.0]
    state_table = []
    for b in table_b:
        h = h_func(B0(b, phi, theta)).full()
        h_gs = qt.Qobj(h[np.ix_(idx["GS"], idx["GS"])])
        h_es = qt.Qobj(h[np.ix_(idx["ES"], idx["ES"])])
        _, evg = h_gs.eigenstates()
        _, eve = h_es.eigenstates()
        state_table.append({
            "B": b,
            "GS": [superposition_label(v, gs_labels) for v in evg],
            "ES": [superposition_label(v, es_labels) for v in eve],
        })

    # zoom windows (x_center, x_half, y_half) about the anti-crossings; y centered on 0 MHz
    # (where m_s=0 and m_s=-1 meet). ES window sits on the ESLAC / ISC region.
    if has_hf:
        zoom_gs, zoom_es = (P.D_GS / P.MU_E, 15.0, 10.0), (496.0, 60.0, 50.0)
    else:
        zoom_gs, zoom_es = (P.D_GS / P.MU_E, 15.0, 10.0), (D_ES / P.MU_E, 15.0, 10.0)
    return {"fields": np.asarray(fields), "model": model,
            "energies_gs": np.asarray(energies_gs), "energies_es": np.asarray(energies_es),
            "zoom_gs": zoom_gs, "zoom_es": zoom_es,
            "table_b": list(table_b), "state_table": state_table}


def compute_populations(field: float = P.odmr_field, t_prepare: float = 10.0,    # field G; times us
                        t_wait: float = 1.0, t_readout: float = 6.0,
                        mw_time: float | None = 5.0, model_label: str = "no-HF",
                        k_index: int = K_IND) -> dict:
    """Population dynamics over a Laser -> Free -> MW -> Laser readout sequence.

    ``mw_time`` (us) is the MW-on duration (masters default 5.0); ``mw_time=None`` uses a
    single pi-pulse ``pi/om_r``. ``model_label`` selects no-HF (7-level) or Doherty/Duarte
    (14-level). ``k_index`` selects the K_S transition-rate set.
    """
    model, has_hf = MODELS[model_label]
    state = initial_state(has_hf)
    exp_ops = measurement_operators(has_hf)
    drive = P.D_GS - P.MU_E * field
    rabi = P.odmr_rabi
    field_vec = B0(field, 0.0, 0.0)
    mw_duration = (np.pi / rabi) if mw_time is None else mw_time
    segments = [
        (t_prepare, "Laser", P.odmr_pump_rate),
        (t_wait, "Free", 0.0),
        (mw_duration, "MW", 0.0),
        (t_readout, "Laser", P.odmr_pump_rate),
    ]
    results, tis, tfs = [], [], []
    ti = 0.0
    for duration, mode, pump in segments:
        tis.append(ti)
        tf, result = model(duration, state, b=field_vec, om_r=rabi, om=drive, w_p=pump,
                           ti=ti, mode=mode, k_index=k_index, progress_bar="OFF")
        results.append(result)
        state = result.states[-1]
        tfs.append(tf)
        ti = tf
    populations = np.real(np.array(
        [np.concatenate([qt.expect(op, res.states) for res in results]) for op in exp_ops]
    ))
    times = np.concatenate([res.times for res in results])
    return {"populations": populations, "times": times,
            "tis": np.asarray(tis), "tfs": np.asarray(tfs)}


def compute_populations_rates(model_label: str = "no-HF", k_indices: list[int] | None = None,
                              t_prepare: float = 10.0, t_wait: float = 2.0,
                              mw_time: float = 5.0, t_readout: float = 5.0) -> dict:
    """Readout PL trace (sum of excited populations) over a Laser->Free->MW->Laser sequence,
    one curve per K_S transition-rate set (masters 'Comparison of Transition Rates')."""
    if k_indices is None:
        k_indices = list(range(len(K_S)))
    curves, times = {}, None
    for k in tqdm(k_indices, desc=f"K_S populations [{model_label}]"):
        d = compute_populations(model_label=model_label, k_index=k, t_prepare=t_prepare,
                                t_wait=t_wait, mw_time=mw_time, t_readout=t_readout)
        pops = d["populations"]
        curves[f"K_S[{k}]"] = pops[3] + pops[4] + pops[5]
        times = d["times"]
    return {"times": times, "curves": curves, "model": model_label}


def compute_populations_ks_comparison(model_label: str = "no-HF",
                                      k_indices: list[int] | None = None,
                                      highlight_k: int = K_IND, t_prepare: float = 10.0,
                                      t_wait: float = 2.0, mw_time: float = 5.0,
                                      t_readout: float = 5.0) -> dict:
    """Full population dynamics (n1..n7, n_c) over a Laser->Free->MW->Laser sequence, one set per
    K_S transition-rate set (masters 'Comparison of Transition Rates', plots.ipynb Cell 96). The
    plot overlays all sets and highlights ``highlight_k``."""
    if k_indices is None:
        k_indices = list(range(len(K_S)))
    per_k, times = {}, None
    for k in tqdm(k_indices, desc=f"K_S populations [{model_label}]"):
        d = compute_populations(model_label=model_label, k_index=k, t_prepare=t_prepare,
                                t_wait=t_wait, mw_time=mw_time, t_readout=t_readout)
        per_k[k] = d["populations"]
        times = d["times"]
    return {"times": times, "per_k": per_k, "highlight_k": highlight_k, "model": model_label}


def compute_photoluminescence(powers: np.ndarray, field: float = P.odmr_field,
                              laser_time: float = 10.0) -> dict:
    """Steady-state PL (excited populations) vs laser pump rate, for the no-HF model."""
    model = dynamics_no
    exp_ops = measurement_operators(False)
    pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
    drive = P.D_GS - P.MU_E * field
    field_vec = B0(field, 0.0, 0.0)
    pl = []
    for pump in tqdm(powers, desc="PL vs power"):
        _, result = model(laser_time, initial_state(False), b=field_vec, om_r=P.odmr_rabi,
                          om=drive, w_p=pump, ti=0.0, mode="Laser", progress_bar="OFF")
        pl.append(float(np.real(qt.expect(pl_operator, result.states[-1]))))
    return {"powers": np.asarray(powers), "pl": np.asarray([pl]), "labels": np.asarray(["no-HF"])}


def compute_pl_traces(w_p_values: np.ndarray, init_label: str = "ms0", field: float = 100.0,
                      laser_time: float = 10.0, weighting: str = "magaletti") -> dict:
    """PL time-traces (excited-state population vs time) under continuous laser, one curve per
    pump rate ``W_p``. ``weighting='hirose'`` scales by the radiative rate (rate-weighted PL).
    ``init_label`` in {ms0, ms-1, super}. Reproduces the masters Magaletti/Hirose PL plots."""
    model = dynamics_no
    exp_ops = measurement_operators(False)
    pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
    drive = P.D_GS - P.MU_E * field
    field_vec = B0(field, 0.0, 0.0)
    inits = {"ms0": N1, "ms-1": N2,
             "super": ((N1 + N2) / 2)}  # ms0, ms-1, even GS mix
    init_state = inits.get(init_label, N1)
    rad_rate = K_S[K_IND][0]  # k41 radiative rate (MHz) for the Hirose weighting
    curves, times = {}, None
    for w in tqdm(w_p_values, desc=f"PL traces [{weighting}]"):
        _, result = model(laser_time, init_state, b=field_vec, om_r=P.odmr_rabi, om=drive,
                          w_p=w, ti=0.0, mode="Laser", progress_bar="OFF")
        pl = np.real(qt.expect(pl_operator, result.states))
        if weighting == "hirose":
            pl = pl * rad_rate
        curves[f"W_p={w:.2f}"] = pl
        times = result.times
    return {"times": times, "curves": curves, "weighting": weighting, "field": field,
            "init": init_label}


def compute_pl_preparations(model_label: str = "no-HF", field: float = 100.0,
                            rabi: float | None = None, laser_time: float = 10.0,
                            free_time: float = 1.0) -> dict:
    """Readout PL for three spin preparations |0>, (|0>+|1>)/sqrt(2), |1>, two ways:
    ``pure`` = laser-only readout of the prepared GS state; ``prepared`` = the readout laser of a
    full Laser->Free->MW(dt_mw)->Laser sequence (dt_mw in {0, pi/2, pi}/rabi). Reproduces the
    masters pure-vs-prepared PL plots (plots.ipynb Cells 99-101 / 103-105; dissertation Figs 19/20).
    """
    model, has_hf = MODELS[model_label]
    rabi = P.odmr_rabi if rabi is None else rabi
    exp_ops = measurement_operators(has_hf)
    pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
    drive = P.D_GS - P.MU_E * field
    field_vec = B0(field, 0.0, 0.0)
    pump = P.odmr_pump_rate

    labels = [r"$|0\rangle$", r"$\frac{|0\rangle+|1\rangle}{\sqrt{2}}$", r"$|1\rangle$"]
    gs_states = [N1, (N1 + N2 + NC + NC.dag()) / 2, N2]  # ms0, superposition, ms-1
    if has_hf:
        gs_states = [(s & ID_N15) / 2 for s in gs_states]
    dt_mws = [0.0, 0.5 * np.pi / rabi, np.pi / rabi]

    pure, prepared, times = {}, {}, None
    for lbl, pstate, dt_mw in zip(labels, gs_states, dt_mws):
        # pure: laser-only readout of the prepared pure state
        _, res = model(laser_time, pstate, b=field_vec, om_r=rabi, om=drive, w_p=pump,
                       ti=0.0, mode="Laser", progress_bar="OFF")
        pure[lbl] = np.real(qt.expect(pl_operator, res.states))
        times = res.times - res.times[0]
        # prepared: full sequence, keep the readout-laser segment
        state = initial_state(has_hf)
        ti = 0.0
        for dt, mode in [(laser_time, "Laser"), (free_time, "Free"),
                         (dt_mw, "MW"), (laser_time, "Laser")]:
            tf, res = model(dt, state, b=field_vec, om_r=rabi, om=drive, w_p=pump,
                            ti=ti, mode=mode, progress_bar="OFF")
            state = res.states[-1]
            ti = tf
        prepared[lbl] = np.real(qt.expect(pl_operator, res.states))  # last (readout) segment
    return {"times": np.asarray(times), "labels": labels, "pure": pure, "prepared": prepared,
            "field": field, "rabi": rabi, "model": model_label}


def compute_odmr(model_labels: list[str], field: float = P.odmr_field, n_points: int = 10,
                 duration: float = 10.0, pulsed: bool = False, rabi: float | None = None,
                 es_windows: bool = False, return_readout_trace: bool = False,
                 pmap: str = P.DEFAULT_MAP, num_cpus: int | None = None) -> dict:
    """CW (or pulsed) ODMR PL vs frequency for the given models. ``rabi`` overrides the Rabi
    frequency (e.g. pi/T2, 2pi/T2 variants); defaults to the ODMR Rabi. ``es_windows=True`` adds
    dense ±30 MHz sampling around the excited-state resonances (the ES dips at 506/1025 G in CW).
    ``return_readout_trace=True`` additionally returns, per model, the per-frequency readout PL trace
    and its time axis (``readout_traces``/``readout_times``/``t_readout``) so the spectrum can be
    re-integrated over an SNR-optimal window via :func:`integrate_readout`.
    ``pmap`` names the QuTiP map backend for the frequency sweep (``serial_map``/
    ``parallel_map``/``loky_pmap``/``mpi_pmap``) — pick with the Tutorial 2 benchmark.
    ``num_cpus`` caps the map workers (``None`` = all cores); lower it if the kernel
    gets OOM-killed."""
    om_r = P.odmr_rabi if rabi is None else rabi
    mw_frequencies = P.odmr_frequency_sweep(field, n_points=n_points, pulsed=pulsed,
                                            es_windows=es_windows)
    field_vec = B0(field, 0.0, 0.0)
    t_readout = 6.0 if pulsed else duration
    spectra: dict = {}
    traces: dict = {}
    trace_times: dict = {}
    for label in model_labels:
        model, has_hf = MODELS[label]
        exp_ops = measurement_operators(has_hf)
        state = initial_state(has_hf)
        if pulsed:
            _, pl_signal, times, populations, _ = P.pulsed_odmr(
                10.0, 1.0, 6.0, mw_frequencies, model, state, exp_ops, b=field_vec,
                om_r=om_r, pmap=pmap, num_cpus=num_cpus, keep_results=False)
        else:
            _, pl_signal, times, populations, _ = P.cw_odmr(
                duration, mw_frequencies, model, state, exp_ops, b=field_vec,
                om_r=om_r, pmap=pmap, num_cpus=num_cpus, keep_results=False)
        spectra[label] = np.real(np.asarray(pl_signal))
        if return_readout_trace:
            traces[label], trace_times[label] = _readout_traces(populations, times, pulsed,
                                                                t_readout)
    out = {"mw_frequencies": mw_frequencies, "field": field, "rabi": om_r,
           "spectra": spectra, "pulsed": pulsed}
    if return_readout_trace:
        out["readout_traces"] = traces
        out["readout_times"] = trace_times
        out["t_readout"] = t_readout
    return out


def _readout_traces(populations, times, pulsed: bool, t_readout: float):
    """Per-frequency readout-segment PL trace ``N4+N5+N6`` and a local time axis (starting at 0),
    extracted from the populations/times a protocol already evolved (no extra mesolve). For pulsed
    ODMR only the final ``t_readout`` laser segment is kept; for CW the whole evolution is the
    measurement. Used by :func:`integrate_readout` to re-integrate over a shorter (SNR-optimal)
    window without changing the dynamics."""
    out_traces: list[np.ndarray] = []
    out_times: list[np.ndarray] = []
    if not pulsed:
        t = np.asarray(times, dtype=float)
        t = t - t[0]
        for i in range(len(populations)):
            pl = np.real(populations[i][3] + populations[i][4] + populations[i][5])
            out_traces.append(np.asarray(pl, dtype=float))
            out_times.append(t)
    else:
        for i in range(len(populations)):
            pops = populations[i]
            ti = np.asarray(times[i], dtype=float)
            pl = np.real(pops[3] + pops[4] + pops[5])
            mask = ti >= (ti[-1] - t_readout - 1e-9)  # keep the final readout laser segment
            out_traces.append(np.asarray(pl, dtype=float)[mask])
            out_times.append(ti[mask] - ti[mask][0])
    return out_traces, out_times


def integrate_readout(trace: np.ndarray, times: np.ndarray,
                      window_us: float | None = None) -> float:
    """Integrate a readout PL trace over the first ``window_us`` microseconds (``None`` -> the full
    trace). Using the SNR-optimal readout time as ``window_us`` reproduces the spectrum that would be
    obtained by integrating the signal only over that window, while the underlying dynamics stay the
    same."""
    trace = np.asarray(trace, dtype=float)
    times = np.asarray(times, dtype=float)
    if window_us is None:
        return float(np.trapezoid(trace, times))
    mask = times <= (times[0] + window_us + 1e-9)
    if mask.sum() < 2:
        return float(trace[0]) if trace.size else 0.0
    return float(np.trapezoid(trace[mask], times[mask]))


def compute_odmr_contrast(model_labels: list[str], field: float = P.odmr_field,
                          n_points: int = 10, duration: float = 10.0,
                          pulsed: bool = False, rabi: float | None = None,
                          es_windows: bool = False, pmap: str = P.DEFAULT_MAP,
                          num_cpus: int | None = None) -> dict:
    """ODMR spectra plus the bright/dark readout references ``s0``/``s1`` per model, so the
    spectra can be contrast-normalized as ``max_reg((flur - s1)/(s0 - s1))`` (masters
    plots.ipynb:5177-5318). Returns the same payload as :func:`compute_odmr` with extra
    ``s0``/``s1`` dicts keyed by model label."""
    om_r = P.odmr_rabi if rabi is None else rabi
    mw_frequencies = P.odmr_frequency_sweep(field, n_points=n_points, pulsed=pulsed,
                                            es_windows=es_windows)
    field_vec = B0(field, 0.0, 0.0)
    spectra, s0s, s1s = {}, {}, {}
    for label in model_labels:
        model, has_hf = MODELS[label]
        exp_ops = measurement_operators(has_hf)
        state = initial_state(has_hf)
        pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
        s0, s1, _, _ = P.readout_contrast(model, state, pl_operator, field,
                                          P.odmr_pump_rate, P.odmr_pump_rate, om_r)
        if pulsed:
            _, pl_signal, *_ = P.pulsed_odmr(10.0, 1.0, 6.0, mw_frequencies, model, state,
                                             exp_ops, b=field_vec, om_r=om_r, pmap=pmap,
                                             num_cpus=num_cpus, keep_results=False)
        else:
            _, pl_signal, *_ = P.cw_odmr(duration, mw_frequencies, model, state, exp_ops,
                                         b=field_vec, om_r=om_r, pmap=pmap,
                                         num_cpus=num_cpus, keep_results=False)
        spectra[label] = np.real(np.asarray(pl_signal))
        s0s[label], s1s[label] = float(np.real(s0)), float(np.real(s1))
    return {"mw_frequencies": mw_frequencies, "field": field, "rabi": om_r,
            "spectra": spectra, "pulsed": pulsed, "s0": s0s, "s1": s1s}


def compute_ramsey(model_labels: list[str], free_times: np.ndarray, field: float = 0.0,
                   t_prepare: float = 10.0, t_wait: float = 1.0, t_readout: float = 6.0,
                   rabi: float | None = None, retrack_drive: bool = True,
                   pmap: str = P.DEFAULT_MAP, num_cpus: int | None = None) -> dict:
    """Ramsey contrast-normalized signal vs interrogation time, for the given models.
    ``rabi`` overrides the Rabi frequency (pi/T2, 2pi/T2, 10pi/T2 variants).

    ``retrack_drive`` (default ``True``) sets the MW drive on resonance for the field
    (``drive = D_GS - MU_E*field``); the fringe then sits at the (field-independent) hyperfine
    detuning and carries no information about B. Set ``retrack_drive=False`` to **fix** the
    drive at the zero-field resonance (``drive = D_GS``); the detuning is then ``MU_E*field``,
    observable as a fringe at ``MU_E*B/2pi`` MHz (units convention — see
    the README section "Units convention"), so the field is recoverable from a single sweep via
    :func:`core.protocols.analysis.field_from_fringe` (``B = 2pi*f_fringe/MU_E``)."""
    drive = (P.D_GS - P.MU_E * field) if retrack_drive else P.D_GS
    field_vec = B0(field, 0.0, 0.0)
    rabi = P.default_rabi if rabi is None else rabi
    signals = {}
    for label in model_labels:
        model, has_hf = MODELS[label]
        exp_ops = measurement_operators(has_hf)
        state = initial_state(has_hf)
        pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
        s0, s1, _, _ = P.readout_contrast(model, state, pl_operator, field,
                                          P.default_pump_rate, P.ramsey_pump_rate, rabi)
        _, pl_signal, *_ = P.ramsey_sweep(t_prepare, t_wait, free_times, t_readout, model,
                                          state, exp_ops, field_vec, rabi,
                                          P.default_pump_rate, drive, pmap=pmap,
                                          num_cpus=num_cpus, keep_results=False)
        signals[label] = {"signal": np.real(pf.ramsey_contrast_signal(pl_signal, s0, s1)),
                          "has_hyperfine": has_hf}
    return {"free_times": np.asarray(free_times), "field": field, "rabi": rabi,
            "retrack_drive": retrack_drive, "drive": float(drive), "signals": signals}


def _single_pl_field(b, *, model, theta, rabi, pump, laser_time, free_time,
                     state0, pl_operator):
    """Steady-state PL at one field value: Laser -> Free -> Laser, then ``expect(pl_op)``.
    Module-level so the pmap backends can pickle it."""
    field_vec = B0(b, 0.0, theta)
    drive = P.D_GS - P.MU_E * field_vec[2]
    state = state0
    for dt, mode in [(laser_time, "Laser"), (free_time, "Free"), (laser_time, "Laser")]:
        _, r = model(dt, state, b=field_vec, om_r=rabi, om=drive, w_p=pump,
                     ti=0.0, mode=mode, progress_bar="OFF")
        state = r.states[-1]
    return float(np.real(qt.expect(pl_operator, state)))


def compute_pl_vs_b(model_labels: list[str], fields: np.ndarray | None = None,
                    angles_deg: list[float] | None = None,
                    laser_time: float = 10.0, free_time: float = 1.0,
                    pump: float = 2.0, pmap: str = P.DEFAULT_MAP,
                    num_cpus: int | None = None) -> dict:
    """Steady-state PL (excited populations) vs magnetic field, for several orientation
    angles. FULL masters defaults: B = 0..1300 G step 5, angles {0,0.5,1,4,8,10} deg.
    ``pmap`` names the QuTiP map backend for the field sweep (``serial_map``/
    ``parallel_map``/``loky_pmap``/``mpi_pmap``) — pick with the Tutorial 2 benchmark.
    ``num_cpus`` caps the map workers (``None`` = all cores); lower it if the kernel
    gets OOM-killed."""
    if fields is None:
        fields = np.arange(0.0, 1301.0, 5.0)
    if angles_deg is None:
        angles_deg = [0.0, 0.5, 1.0, 4.0, 8.0, 10.0]
    rabi = P.default_rabi
    curves: dict[str, dict[str, np.ndarray]] = {}
    for label in model_labels:
        model, has_hf = MODELS[label]
        state0 = initial_state(has_hf)
        exp_ops = measurement_operators(has_hf)
        pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
        per_angle = {}
        for adeg in angles_deg:
            print(f"PL vs B [{label}] {adeg}deg:")
            run_single = partial(_single_pl_field, model=model, theta=np.deg2rad(adeg),
                                 rabi=rabi, pump=pump, laser_time=laser_time,
                                 free_time=free_time, state0=state0,
                                 pl_operator=pl_operator)
            pl = list(P.resolve_map(pmap)(run_single, fields, progress_bar="tqdm",
                                          map_kw={"fail_fast": True,
                                                  "num_cpus": num_cpus}))
            per_angle[f"{adeg}deg"] = np.asarray(pl)
        curves[label] = per_angle
    return {"fields": np.asarray(fields), "angles_deg": np.asarray(angles_deg), "curves": curves}


def compute_snr(readtimes: np.ndarray | None = None, readout_pumps: np.ndarray | None = None,
                rabis: np.ndarray | None = None, init_pumps: np.ndarray | None = None,
                field: float = 100.0, rabi0: float = 15.8, init_pump: float = 2.0,
                method: str = "coordinate", max_iters: int = 8, tol: float = 1e-3) -> dict:
    """Iteratively optimize the readout SNR ``(s0-s1)/sqrt((s0+s1)/2)`` over readtime, readout
    pump, Rabi, and init pump until convergence (or ``max_iters``).

    ``method="coordinate"`` cycles 1-D grid argmax over each parameter (re-checking the others
    each cycle); ``method="torch"`` runs Adam on finite-difference gradients (needs the optional
    ``torch`` dependency). After optimizing, a 1-D display sweep is taken for each parameter with
    the others held at the optimum. FULL masters grids by default.
    """
    from .optimize import coordinate_ascent, torch_finite_diff

    model = dynamics_no
    state = initial_state(False)
    pl_operator = N4 + N5 + N6

    def snr_at(readtime, readout_pump, rabi, init_pump):
        s0, s1, _, _ = P.readout_contrast(model, state, pl_operator, field, init_pump,
                                          readout_pump, rabi, readtime=readtime)
        denom = np.sqrt(0.5 * (s0 + s1))
        return float(np.real((s0 - s1) / denom)) if denom > 0 else 0.0

    readtimes = np.linspace(0.5, 4.0, 35) if readtimes is None else np.asarray(readtimes)
    readout_pumps = np.linspace(0.5, 5.5, 50) if readout_pumps is None else np.asarray(readout_pumps)
    rabis = np.linspace(4.0, 22.0, 100) if rabis is None else np.asarray(rabis)
    init_pumps = np.linspace(0.5, 5.5, 50) if init_pumps is None else np.asarray(init_pumps)
    grids = {"readtime": readtimes, "readout_pump": readout_pumps,
             "rabi": rabis, "init_pump": init_pumps}
    x0 = {"readtime": float(np.median(readtimes)), "readout_pump": init_pump,
          "rabi": rabi0, "init_pump": init_pump}

    if method == "torch":
        bounds = {n: (float(g.min()), float(g.max())) for n, g in grids.items()}
        opt_res = torch_finite_diff(snr_at, x0, bounds, max_iters=max_iters, tol=tol)
    else:
        opt_res = coordinate_ascent(snr_at, grids, x0, max_iters=max_iters, tol=tol)
    opt = opt_res["optimum"]

    # 1-D display sweeps with the other parameters fixed at the optimum
    def sweep(name, values):
        fixed = {k: v for k, v in opt.items() if k != name}
        return np.array([snr_at(**{**fixed, name: float(v)})
                         for v in tqdm(values, desc=f"SNR sweep: {name}")])

    return {
        "readtimes": readtimes, "snr_readtime": sweep("readtime", readtimes),
        "readout_pumps": readout_pumps, "snr_readout": sweep("readout_pump", readout_pumps),
        "rabis": rabis, "snr_rabi": sweep("rabi", rabis),
        "init_pumps": init_pumps, "snr_init": sweep("init_pump", init_pumps),
        "optimum": opt, "history": opt_res["history"],
        "converged": opt_res["converged"], "iterations": opt_res["iterations"],
        "method": method,
    }


def _sample_std(xs: list[float]) -> float:
    """Sample standard deviation (ddof=1), matching the dissertation's ``statistics.stdev``;
    0.0 for a single sample (where ``statistics.stdev`` would raise)."""
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def _benchmark_single(payload: tuple[str, float]) -> int:
    """One laser->free->MW->laser-MW sequence for a model (top-level so it is picklable by loky).

    As in the dissertation's ``perform()``: segment times chain (each segment's ``ti`` is the
    previous segment's ``tf``) and every segment's full mesolve Result (states stored) is
    appended to an array during the timed run, so the timing includes that memory cost. The
    final laser-MW segment is an addition beyond the dissertation benchmark, which ran only
    the first three segments."""
    label, field = payload
    model, has_hf = MODELS[label]
    state = initial_state(has_hf)
    field_vec = B0(field, 0.0, 0.0)
    drive = P.D_GS - P.MU_E * field
    results = np.array([])
    ti = 0.0
    for dt, mode in [(10.0, "Laser"), (1.0, "Free"), (5.0, "MW"), (5.0, "Laser-MW")]:
        tf, r = model(dt, state, b=field_vec, om_r=P.default_rabi, om=drive,
                      w_p=P.default_pump_rate, ti=ti, mode=mode, progress_bar="OFF")
        results = np.append(results, r)
        state = r.states[-1]
        ti = tf
    return 0


def compute_benchmark(model_labels: list[str] | None = None, runs: int = 8, repeats: int = 5,
                      field: float = 100.0, num_cpus: int | None = None) -> dict:
    """Time ``runs`` sequences per model, serial vs parallel (loky), over ``repeats`` trials.

    The serial-vs-parallel ratio depends strongly on the OS (process spawn vs fork), so the platform
    the timings were produced on is recorded in the returned ``platform``/``platform_system`` keys.
    ``num_cpus`` caps the map workers (``None`` = all cores)."""
    import platform as _platform
    if model_labels is None:
        model_labels = ["no-HF", "Doherty", "Duarte"]
    results = {}
    for label in tqdm(model_labels, desc="benchmark"):
        payloads = [(label, field)] * runs
        seq_times, par_times = [], []
        for _ in tqdm(range(repeats), desc=f"  {label} repeats", leave=False):
            t0 = time.perf_counter()
            for p in payloads:
                _benchmark_single(p)
            seq_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            qt.loky_pmap(_benchmark_single, payloads,
                         map_kw={"fail_fast": True, "num_cpus": num_cpus})  # type: ignore
            par_times.append(time.perf_counter() - t0)
        results[label] = {
            "seq_mean": float(np.mean(seq_times)), "seq_std": _sample_std(seq_times),
            "par_mean": float(np.mean(par_times)), "par_std": _sample_std(par_times),
        }
    return {"labels": model_labels, "results": results, "runs": runs, "repeats": repeats,
            "platform_system": _platform.system(), "platform": _platform.platform()}


def compute_spin_echo(model_labels: list[str], echo_times: np.ndarray | None = None,
                      field: float = 0.0, t_prepare: float = 10.0, t_wait: float = 1.0,
                      t_readout: float = 6.0, rabi: float | None = None,
                      pmap: str = P.DEFAULT_MAP, num_cpus: int | None = None) -> dict:
    """Hahn echo: contrast-normalized signal vs total echo time, per model. ``rabi`` overrides the
    Rabi frequency (pi/T2, 2pi/T2, 10pi/T2 variants), matching the Ramsey multi-Rabi sweeps."""
    if echo_times is None:
        echo_times = np.linspace(0.05, 5.0, 200)
    drive = P.D_GS - P.MU_E * field
    field_vec = B0(field, 0.0, 0.0)
    rabi = P.default_rabi if rabi is None else rabi
    signals = {}
    for label in model_labels:
        model, has_hf = MODELS[label]
        exp_ops = measurement_operators(has_hf)
        state = initial_state(has_hf)
        pl_operator = exp_ops[3] + exp_ops[4] + exp_ops[5]
        s0, s1, _, _ = P.readout_contrast(model, state, pl_operator, field,
                                          P.default_pump_rate, P.ramsey_pump_rate, rabi)
        _, pl_signal, *_ = P.spin_echo_sweep(t_prepare, t_wait, echo_times, t_readout, model,
                                             state, exp_ops, field_vec, rabi,
                                             P.default_pump_rate, drive, pmap=pmap,
                                             num_cpus=num_cpus, keep_results=False)
        signals[label] = np.real(pf.ramsey_contrast_signal(pl_signal, s0, s1))
    return {"echo_times": np.asarray(echo_times), "field": field, "rabi": rabi,
            "drive": float(drive), "signals": signals}


def dynamics_doh_2pi(dt, init_state, b=None, om_r=0.0, om=None, p=0.0, w_p=0.0,
                     k_index: int = K_IND, ti: float = 0.0, mode: str = "Free",
                     progress_bar: str = "OFF", i: int = 0):
    """Doherty dynamics with the *static* Hamiltonian (and the drive frequency) scaled by 2pi.

    What-if variant for the per-tutorial units-convention appendices
    (the README section "Units convention"): QuTiP expects angular frequencies, so a fully
    physical model needs the static linear-MHz constants multiplied by 2pi. The drive
    *coupling* ``om_r`` is already angular and every Lindblad rate is already a linear
    us^-1 rate, so both stay untouched. Same keyword API as ``dynamics_doh_hf``; top-level
    (not a closure) so loky can pickle it for parallel sweeps. The shipped ``core.models``
    keep the documented convention — this variant exists only for the comparisons and never
    replaces them.
    """
    two_pi = 2 * np.pi
    drive_on = mode in ("MW", "Laser-MW")
    pump_on = mode in ("Laser", "Laser-MW")
    ham = H_doh_hf(b, om_r if drive_on else 0.0)
    ham = [two_pi * ham[0], two_pi * ham[1], *ham[2:]]  # NV static + nuclear Zeeman terms
    c_ops = L_doh_hf(w_p if pump_on else 0.0, k_index=k_index)
    t_bins = 1000 if dt <= 5 else 5000
    tf = ti + dt
    result = qt.mesolve(ham, init_state, np.linspace(ti, tf, t_bins + 1), c_ops,
                        args={"w": two_pi * (om if om is not None else 0.0), "p": p},
                        options={"store_states": True})
    return tf, result


def dynamics_no_2pi(dt, init_state, b=None, om_r=0.0, om=None, p=0.0, w_p=0.0,
                    k_index: int = K_IND, ti: float = 0.0, mode: str = "Free",
                    progress_bar: str = "OFF", i: int = 0):
    """no-HF dynamics with the *static* Hamiltonian (and drive frequency) scaled by 2pi.

    The 7-level analogue of :func:`dynamics_doh_2pi`, used by the populations appendix as a
    null control: without hyperfine and with the drive retracked to resonance the detuning is
    zero, so the two conventions should coincide.
    """
    two_pi = 2 * np.pi
    drive_on = mode in ("MW", "Laser-MW")
    pump_on = mode in ("Laser", "Laser-MW")
    ham = H_no(b, om_r if drive_on else 0.0)
    ham = [two_pi * ham[0], *ham[1:]]  # single static term (no nuclear part)
    c_ops = L_no(w_p if pump_on else 0.0, k_index=k_index)
    t_bins = 1000 if dt <= 5 else 5000
    tf = ti + dt
    result = qt.mesolve(ham, init_state, np.linspace(ti, tf, t_bins + 1), c_ops,
                        args={"w": two_pi * (om if om is not None else 0.0), "p": p},
                        options={"store_states": True})
    return tf, result


# Convention pair used by every per-tutorial 2pi-comparison appendix (Doherty only).
_2PI_CONVENTIONS = (("current", dynamics_doh_hf), ("2pi", dynamics_doh_2pi))


def _odmr_2pi_cw_point(w, *, model, state, b, rabi, pl_op):
    """One CW-ODMR point for the 2pi-comparison appendix (top-level for loky)."""
    _, res = model(10.0, state, b=b, om_r=rabi, om=w,
                   w_p=P.odmr_pump_rate / P.odmr_pump_factor, ti=0.0,
                   mode="Laser-MW", progress_bar="OFF")
    return float(np.real(np.sum(qt.expect(pl_op, res.states))))


def _odmr_2pi_pulsed_point(w, *, model, state, b, rabi, pl_op):
    """One pulsed-ODMR point for the 2pi-comparison appendix (top-level for loky).

    Laser prep -> free -> pi pulse -> laser readout; PL summed over all segments, matching
    :func:`core.protocols.pulsed_odmr_serial`.
    """
    segments = [(5.0, "Laser", P.default_pump_rate), (0.5, "Free", 0.0),
                (np.pi / rabi, "MW", 0.0), (4.0, "Laser", P.odmr_pump_rate)]
    s, ti, pl = state, 0.0, 0.0
    for dt, mode, pump in segments:
        ti, res = model(dt, s, b=b, om_r=rabi, om=w, w_p=pump,
                        ti=ti, mode=mode, progress_bar="OFF")
        pl += float(np.real(np.sum(qt.expect(pl_op, res.states))))
        s = res.states[-1]
    return pl


def compute_odmr_2pi_comparison(field: float = 100.0, n_points: int | None = None,
                                rabi: float | None = None, k_index: int = K_IND,
                                pmap: str = P.DEFAULT_MAP,
                                num_cpus: int | None = None) -> dict:
    """Full CW + pulsed ODMR sweep: current units convention vs a 2pi-fixed Doherty model.

    Sweeps the same MW frequency grid as the section-1 spectra
    (:func:`core.protocols.odmr_frequency_sweep`; ``n_points=None`` = the dense masters
    sweep covering **both** Zeeman resonances, an integer = a coarse full-range sweep), once
    with the shipped convention and once with the static Hamiltonian scaled by 2pi
    (:func:`dynamics_doh_2pi`). Dip *positions* are convention-immune; dip *widths* on the
    physical axis shrink ~2pi with the fix, which is what decides whether the N-15 hyperfine
    doublets (split A_GS_par ~ 3 MHz around each resonance) resolve.

    ``rabi`` defaults to ``pi/T2_GS`` (low power broadening — at the default 15.7 rad/us even
    the 2pi-fixed doublets stay buried). ``pmap`` names the QuTiP map backend for the
    frequency grid (pick with the Tutorial 2 benchmark; a parallel backend is recommended —
    the 2pi solves are several times slower); only PL scalars are kept, so memory stays flat.

    Returns ``{mw_frequencies, field, rabi, curves}`` with ``curves`` keyed
    ``{cw,pulsed}_{current,2pi}``.
    """
    freqs = P.odmr_frequency_sweep(field, n_points=n_points)
    rabi = (np.pi / 1.5) if rabi is None else rabi  # pi/T2_GS
    b = B0(field, 0.0, 0.0)
    state = initial_state(True)
    exp_ops = measurement_operators(True)
    pl_op = exp_ops[3] + exp_ops[4] + exp_ops[5]

    models = {"current": partial(dynamics_doh_hf, k_index=k_index),
              "2pi": partial(dynamics_doh_2pi, k_index=k_index)}
    points = {"cw": _odmr_2pi_cw_point, "pulsed": _odmr_2pi_pulsed_point}
    mapper = P.resolve_map(pmap)
    curves = {}
    for tag, model in models.items():
        for proto, point in points.items():
            fn = partial(point, model=model, state=state, b=b, rabi=rabi, pl_op=pl_op)
            vals = mapper(fn, freqs, progress_bar="tqdm",
                          map_kw={"fail_fast": True, "num_cpus": num_cpus})  # type: ignore
            curves[f"{proto}_{tag}"] = np.asarray(vals, dtype=float)
    return {"mw_frequencies": np.asarray(freqs), "field": float(field),
            "rabi": float(rabi), "curves": curves}


def compute_populations_2pi_comparison(field: float = 100.0, t_prepare: float = 10.0,
                                       t_wait: float = 1.0, mw_time: float = 5.0,
                                       t_readout: float = 6.0) -> dict:
    """Population dynamics (Laser -> Free -> MW -> Laser): current convention vs 2pi.

    Runs the Doherty pair (``current``/``2pi``) and, as a null control, the no-HF pair
    (``nohf_current``/``nohf_2pi``): without hyperfine and with the retracked drive the
    detuning is zero, so the no-HF conventions should coincide, while the Doherty MW segment
    differs through the convention-scaled hyperfine detunings (±A_par/2 vs ±2pi*A_par/2
    against the same angular Rabi Omega_r) — see the README section "Units convention".
    Returns ``{times, tis, tfs, populations: {current, 2pi, nohf_current, nohf_2pi}}`` with
    populations shaped ``(8, n_times)`` (n1..n7 + n_c).
    """
    drive = P.D_GS - P.MU_E * field
    rabi = P.odmr_rabi
    field_vec = B0(field, 0.0, 0.0)
    segments = [(t_prepare, "Laser", P.odmr_pump_rate), (t_wait, "Free", 0.0),
                (mw_time, "MW", 0.0), (t_readout, "Laser", P.odmr_pump_rate)]
    runs = [("current", dynamics_doh_hf, True), ("2pi", dynamics_doh_2pi, True),
            ("nohf_current", dynamics_no, False), ("nohf_2pi", dynamics_no_2pi, False)]
    populations, times, tis, tfs = {}, None, [], []
    for tag, model, has_hf in runs:
        exp_ops = measurement_operators(has_hf)
        state = initial_state(has_hf)
        results, tis, tfs = [], [], []
        ti = 0.0
        for duration, mode, pump in tqdm(segments, desc=f"populations [{tag}]"):
            tis.append(ti)
            tf, result = model(duration, state, b=field_vec, om_r=rabi, om=drive, w_p=pump,
                               ti=ti, mode=mode, progress_bar="OFF")
            results.append(result)
            state = result.states[-1]
            tfs.append(tf)
            ti = tf
        populations[tag] = np.real(np.array(
            [np.concatenate([qt.expect(op, res.states) for res in results]) for op in exp_ops]))
        times = np.concatenate([res.times for res in results])
    return {"times": times, "tis": np.asarray(tis), "tfs": np.asarray(tfs),
            "populations": populations, "field": float(field), "rabi": float(rabi)}


def compute_pl_2pi_comparison(field: float = 100.0, laser_time: float = 10.0) -> dict:
    """Readout PL traces and contrast, Doherty: current convention vs 2pi.

    Per convention: prepare with a laser pulse, then read the PL trace of the bright state
    (m_s = 0, no MW) and of the dark state (after a pi pulse), mirroring the
    :func:`core.protocols.readout_contrast` sequence; also report its ``(s0, s1)`` references
    and the derived contrast ``(s0 - s1)/s0``. Returns ``{times, traces{conv: {bright, dark}},
    contrast{conv: {s0, s1, C}}}``.
    """
    exp_ops = measurement_operators(True)
    pl_op = exp_ops[3] + exp_ops[4] + exp_ops[5]
    drive = P.D_GS - P.MU_E * field
    rabi = P.odmr_rabi
    field_vec = B0(field, 0.0, 0.0)
    pump = P.odmr_pump_rate
    traces, contrast, times = {}, {}, None
    for tag, model in _2PI_CONVENTIONS:
        # bright: laser prep -> free -> readout laser (trace)
        state = initial_state(True)
        ti = 0.0
        for dt, mode, w in [(laser_time, "Laser", pump), (1.0, "Free", 0.0)]:
            ti, res = model(dt, state, b=field_vec, om_r=rabi, om=drive, w_p=w,
                            ti=ti, mode=mode, progress_bar="OFF")
            state = res.states[-1]
        prepared, t_prep = state, ti
        _, res = model(laser_time, prepared, b=field_vec, om_r=rabi, om=drive, w_p=pump,
                       ti=t_prep, mode="Laser", progress_bar="OFF")
        bright = np.real(qt.expect(pl_op, res.states))
        times = np.asarray(res.times) - res.times[0]
        # dark: pi pulse on the prepared state, then the same readout
        ti2, res = model(np.pi / rabi, prepared, b=field_vec, om_r=rabi, om=drive, w_p=0.0,
                         ti=t_prep, mode="MW", progress_bar="OFF")
        _, res = model(laser_time, res.states[-1], b=field_vec, om_r=rabi, om=drive, w_p=pump,
                       ti=ti2, mode="Laser", progress_bar="OFF")
        dark = np.real(qt.expect(pl_op, res.states))
        traces[tag] = {"bright": bright, "dark": dark}
        s0, s1, _, _ = P.readout_contrast(model, initial_state(True), pl_op, field,
                                          pump, pump, rabi)
        s0, s1 = float(np.real(s0)), float(np.real(s1))
        contrast[tag] = {"s0": s0, "s1": s1, "C": (s0 - s1) / s0 if s0 else float("nan")}
    return {"times": times, "traces": traces, "contrast": contrast,
            "field": float(field), "rabi": float(rabi)}


def compute_pl_vs_b_2pi_comparison(fields: np.ndarray | None = None,
                                   theta: float = 0.0, laser_time: float = 10.0,
                                   free_time: float = 1.0, pump: float = 2.0,
                                   pmap: str = P.DEFAULT_MAP,
                                   num_cpus: int | None = None) -> dict:
    """Steady-state PL vs magnetic field, Doherty: current convention vs 2pi.

    Same Laser -> Free -> Laser loop as :func:`compute_pl_vs_b`, run per convention. The
    GSLAC/ESLAC PL features come from coherent level mixing competing with the (unchanged)
    optical rates, so their shape is convention-sensitive. Returns ``{fields, pl{current,
    2pi}}``. Heavy: ``2*len(fields)`` sequences of 3 solves each. ``pmap`` names the QuTiP
    map backend for the field sweep (``serial_map``/``parallel_map``/``loky_pmap``/
    ``mpi_pmap``) — pick with the Tutorial 2 benchmark.
    """
    if fields is None:
        fields = np.arange(0.0, 1301.0, 20.0)
    rabi = P.default_rabi
    exp_ops = measurement_operators(True)
    pl_op = exp_ops[3] + exp_ops[4] + exp_ops[5]
    pl = {}
    for tag, model in _2PI_CONVENTIONS:
        print(f"PL vs B [{tag}]:")
        run_single = partial(_single_pl_field, model=model, theta=theta, rabi=rabi,
                             pump=pump, laser_time=laser_time, free_time=free_time,
                             state0=initial_state(True), pl_operator=pl_op)
        vals = list(P.resolve_map(pmap)(run_single, fields, progress_bar="tqdm",
                                        map_kw={"fail_fast": True,
                                                "num_cpus": num_cpus}))
        pl[tag] = np.asarray(vals)
    return {"fields": np.asarray(fields), "pl": pl, "theta": float(theta)}


def compute_energy_levels_2pi_comparison(fields: np.ndarray | None = None) -> dict:
    """GS/ES eigen-energies vs field, Doherty: current convention vs eig(2pi*H)/2pi.

    Eigenvalues are linear in H, so the two must agree to machine precision — the numerical
    proof that frequency-domain observables (levels, ODMR dip positions) are immune to the
    units convention. No mesolve; cheap. Returns both level sets + ``max_abs_diff`` (MHz).
    """
    if fields is None:
        fields = np.linspace(0.0, 1500.0, 200)
    idx = SUBSPACE_INDICES[True]
    two_pi = 2 * np.pi
    gs_cur, es_cur, gs_2pi, es_2pi = [], [], [], []
    for field in tqdm(fields, desc="energy levels 2pi comparison"):
        h = STATIC_HAMILTONIANS["Doherty"](B0(field, 0.0, 0.0)).full()
        gs_cur.append(np.linalg.eigvalsh(h[np.ix_(idx["GS"], idx["GS"])]).real)
        es_cur.append(np.linalg.eigvalsh(h[np.ix_(idx["ES"], idx["ES"])]).real)
        h2 = two_pi * h
        gs_2pi.append(np.linalg.eigvalsh(h2[np.ix_(idx["GS"], idx["GS"])]).real / two_pi)
        es_2pi.append(np.linalg.eigvalsh(h2[np.ix_(idx["ES"], idx["ES"])]).real / two_pi)
    gs_cur, es_cur = np.asarray(gs_cur), np.asarray(es_cur)
    gs_2pi, es_2pi = np.asarray(gs_2pi), np.asarray(es_2pi)
    max_diff = float(max(np.max(np.abs(gs_cur - gs_2pi)), np.max(np.abs(es_cur - es_2pi))))
    return {"fields": np.asarray(fields), "gs_current": gs_cur, "es_current": es_cur,
            "gs_2pi": gs_2pi, "es_2pi": es_2pi, "max_abs_diff": max_diff}


def _benchmark_single_2pi(payload: tuple[str, float]) -> int:
    """One laser->free->MW->laser-MW sequence with the 2pi-scaled Doherty model (top-level for
    loky). Same dissertation-style time chaining and Result accumulation as
    :func:`_benchmark_single`."""
    _, field = payload
    state = initial_state(True)
    field_vec = B0(field, 0.0, 0.0)
    drive = P.D_GS - P.MU_E * field
    results = np.array([])
    ti = 0.0
    for dt, mode in [(10.0, "Laser"), (1.0, "Free"), (5.0, "MW"), (5.0, "Laser-MW")]:
        tf, r = dynamics_doh_2pi(dt, state, b=field_vec, om_r=P.default_rabi, om=drive,
                                 w_p=P.default_pump_rate, ti=ti, mode=mode, progress_bar="OFF")
        results = np.append(results, r)
        state = r.states[-1]
        ti = tf
    return 0


def compute_benchmark_2pi_comparison(runs: int = 8, repeats: int = 5,
                                     field: float = 100.0,
                                     num_cpus: int | None = None) -> dict:
    """Benchmark timings, Doherty: current convention vs 2pi, serial and parallel (loky).

    The 2pi-scaled Hamiltonian oscillates ~6x faster (2870 -> ~18050 rad/us), forcing finer
    solver steps — this measures what a fully physical convention would cost. Output shape
    matches :func:`compute_benchmark` so the same plot/table render it.
    """
    import platform as _platform
    singles = {"Doherty": _benchmark_single, "Doherty x2pi": _benchmark_single_2pi}
    results = {}
    for label, single in tqdm(singles.items(), desc="benchmark 2pi"):
        payloads = [("Doherty", field)] * runs
        seq_times, par_times = [], []
        for _ in tqdm(range(repeats), desc=f"  {label} repeats", leave=False):
            t0 = time.perf_counter()
            for pld in payloads:
                single(pld)
            seq_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            qt.loky_pmap(single, payloads,
                         map_kw={"fail_fast": True, "num_cpus": num_cpus})  # type: ignore
            par_times.append(time.perf_counter() - t0)
        results[label] = {
            "seq_mean": float(np.mean(seq_times)), "seq_std": _sample_std(seq_times),
            "par_mean": float(np.mean(par_times)), "par_std": _sample_std(par_times),
        }
    return {"labels": list(singles), "results": results, "runs": runs, "repeats": repeats,
            "platform_system": _platform.system(), "platform": _platform.platform()}


def compute_benchmark_maps(runs: int = 8, repeats: int = 5, field: float = 100.0,
                           model_label: str = "no-HF",
                           num_cpus: int | None = None,
                           skip: dict[str, str] | None = None) -> dict:
    """Time the same batch of sequences through each QuTiP map backend.

    Compares ``serial_map`` (plain loop), ``parallel_map`` (multiprocessing),
    ``loky_pmap`` (loky worker pool — what the sweeps in this repo use) and ``mpi_pmap``
    (MPI; needs the optional ``mpi4py`` and is reported as unavailable otherwise). Which
    backend wins is platform-dependent (fork vs spawn, MPI setup), so run this on the target
    machine and choose the sweep mode accordingly. The section-1 benchmark (serial loop vs
    ``loky_pmap``) follows the dissertation's methodology (plus the added laser-MW segment);
    this is a complementary extra.

    ``skip`` maps backend names to a reason string: those backends are not run and show up
    as unavailable with that reason. Needed for backends that can hang rather than raise —
    e.g. ``mpi_pmap`` after ``loky_pmap`` in the same process (QuTiP warns against mixing
    them), or when OpenMPI's slot limit blocks the worker spawn.

    Returns ``{maps, results{name: {mean, std} | {error}}, runs, repeats, model,
    platform_system, platform}``.
    """
    import platform as _platform
    payloads = [(model_label, field)] * runs
    mappers = ["serial_map", "parallel_map", "loky_pmap", "mpi_pmap"]
    skip = skip or {}
    results: dict[str, dict] = {}
    for name in tqdm(mappers, desc="benchmark maps"):
        if name in skip:
            results[name] = {"error": skip[name]}
            continue
        mapper = getattr(qt, name, None)
        if mapper is None:
            results[name] = {"error": "not available in this qutip build"}
            continue
        times = []
        try:
            for _ in tqdm(range(repeats), desc=f"  {name} repeats", leave=False):
                t0 = time.perf_counter()
                mapper(_benchmark_single, payloads,
                       map_kw={"fail_fast": True, "num_cpus": num_cpus})
                times.append(time.perf_counter() - t0)
        except Exception as exc:  # e.g. mpi_pmap without mpi4py — report, keep going
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        results[name] = {"mean": float(np.mean(times)), "std": _sample_std(times)}
    return {"maps": mappers, "results": results, "runs": runs, "repeats": repeats,
            "model": model_label, "platform_system": _platform.system(),
            "platform": _platform.platform()}


def compute_ramsey_2pi_comparison(free_times: np.ndarray | None = None, field: float = 0.0,
                                  t_prepare: float = 10.0, t_wait: float = 1.0,
                                  t_readout: float = 6.0, pmap: str = P.DEFAULT_MAP,
                                  num_cpus: int | None = None) -> dict:
    """Ramsey contrast signal, Doherty: current convention vs 2pi.

    Same sequence and retracked drive for both; only the free-precession phase rate differs,
    so the fringe moves from the observable ``delta/2pi`` (current) to the physical ``delta``
    (2pi-fixed) while the T2* envelope (Lindblad-side) stays. Returns ``{free_times, field,
    drive, rabi, signals{current, 2pi}}``. Heavy: one full sweep per convention.
    """
    if free_times is None:
        free_times = np.linspace(0.05, 10.0, 200)
    drive = P.D_GS - P.MU_E * field
    field_vec = B0(field, 0.0, 0.0)
    rabi = P.default_rabi
    exp_ops = measurement_operators(True)
    pl_op = exp_ops[3] + exp_ops[4] + exp_ops[5]
    signals = {}
    for tag, model in _2PI_CONVENTIONS:
        state = initial_state(True)
        s0, s1, _, _ = P.readout_contrast(model, state, pl_op, field,
                                          P.default_pump_rate, P.ramsey_pump_rate, rabi)
        _, pl_signal, *_ = P.ramsey_sweep(t_prepare, t_wait, free_times, t_readout, model,
                                          state, exp_ops, field_vec, rabi,
                                          P.default_pump_rate, drive, pmap=pmap,
                                          num_cpus=num_cpus, keep_results=False)
        signals[tag] = np.real(pf.ramsey_contrast_signal(pl_signal, s0, s1))
    return {"free_times": np.asarray(free_times), "field": float(field),
            "drive": float(drive), "rabi": float(rabi), "signals": signals}


def compute_spin_echo_2pi_comparison(echo_times: np.ndarray | None = None, field: float = 0.0,
                                     t_prepare: float = 10.0, t_wait: float = 1.0,
                                     t_readout: float = 6.0,
                                     pmap: str = P.DEFAULT_MAP,
                                     num_cpus: int | None = None) -> dict:
    """Hahn-echo contrast signal, Doherty: current convention vs 2pi.

    The decay time is Lindblad-side (unchanged); any ESEEM modulation frequency scales by
    2pi. Returns ``{echo_times, field, drive, rabi, signals{current, 2pi}}``. Heavy: one full
    sweep per convention.
    """
    if echo_times is None:
        echo_times = np.linspace(0.05, 5.0, 200)
    drive = P.D_GS - P.MU_E * field
    field_vec = B0(field, 0.0, 0.0)
    rabi = P.default_rabi
    exp_ops = measurement_operators(True)
    pl_op = exp_ops[3] + exp_ops[4] + exp_ops[5]
    signals = {}
    for tag, model in _2PI_CONVENTIONS:
        state = initial_state(True)
        s0, s1, _, _ = P.readout_contrast(model, state, pl_op, field,
                                          P.default_pump_rate, P.ramsey_pump_rate, rabi)
        _, pl_signal, *_ = P.spin_echo_sweep(t_prepare, t_wait, echo_times, t_readout, model,
                                             state, exp_ops, field_vec, rabi,
                                             P.default_pump_rate, drive, pmap=pmap,
                                             num_cpus=num_cpus, keep_results=False)
        signals[tag] = np.real(pf.ramsey_contrast_signal(pl_signal, s0, s1))
    return {"echo_times": np.asarray(echo_times), "field": float(field),
            "drive": float(drive), "rabi": float(rabi), "signals": signals}


def compute_transition_rate_comparison(field: float = 150.0, n_points: int = 15,
                                       k_indices: list[int] | None = None,
                                       model_label: str = "no-HF",
                                       pmap: str = P.DEFAULT_MAP,
                                       num_cpus: int | None = None) -> dict:
    """CW-ODMR PL spectra for each K_S transition-rate set (sweeps the model's ``k_index``) for a
    single model, so the K_S comparison can be shown per model (no-HF / Doherty / Duarte)."""
    if k_indices is None:
        k_indices = list(range(len(K_S)))
    sweep = P.odmr_frequency_sweep(field, n_points=n_points)
    model_fn, has_hf = MODELS[model_label]
    exp_ops = measurement_operators(has_hf)
    state = initial_state(has_hf)
    spectra = {}
    for k in k_indices:
        model = partial(model_fn, k_index=k)
        _, pl_signal, *_ = P.cw_odmr(10.0, sweep, model, state, exp_ops,
                                     b=B0(field, 0.0, 0.0), pmap=pmap, num_cpus=num_cpus,
                                     keep_results=False)
        spectra[f"K_S[{k}]"] = np.real(pl_signal)
    return {"mw_frequencies": sweep, "field": field, "spectra": spectra, "model": model_label}


def compute_pure_vs_prepared(field: float = 150.0, n_points: int = 15,
                             pmap: str = P.DEFAULT_MAP,
                             num_cpus: int | None = None) -> dict:
    """CW-ODMR for a pure |0> initial state vs the prepared (GS-equilibrium) state."""
    sweep = P.odmr_frequency_sweep(field, n_points=n_points)
    exp_ops = measurement_operators(False)
    spectra = {}
    for name, state in [("pure |0>", N1), ("prepared (GS eq.)", initial_state(False))]:
        _, pl_signal, *_ = P.cw_odmr(10.0, sweep, dynamics_no, state, exp_ops,
                                     b=B0(field, 0.0, 0.0), pmap=pmap, num_cpus=num_cpus,
                                     keep_results=False)
        spectra[name] = np.real(pl_signal)
    return {"mw_frequencies": sweep, "field": field, "spectra": spectra, "pulsed": False}

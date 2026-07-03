"""Fast smoke / unit tests for the tutorial engine.

These focus on the plotting + optimizer + fit logic added for the dissertation-alignment pass, using
synthetic data and cheap analytic objectives so the suite stays fast (qutip ``mesolve`` sweeps are
heavy — those end-to-end paths are exercised by the in-notebook smoke cells and
``examples/_generate_caches.py``). Two genuinely cheap qutip calls (energy-level diagonalization and
a 2-point photoluminescence solve) keep a minimal end-to-end wiring check.

All plot calls use ``save_as=None`` so nothing is written to disk (and ``Tables/`` is never touched).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import core.plot_funcs as pf  # noqa: E402
from core.plot_funcs.spectra import _decay_time_guess, _fringe_frequency_guess  # noqa: E402
from examples import protocol_runs as E  # noqa: E402
from examples.protocol_runs.optimize import coordinate_ascent, torch_finite_diff  # noqa: E402


def _close(obj) -> None:
    plt.close(obj[0] if isinstance(obj, tuple) else obj)


# --------------------------------------------------------------------------- plotting / styling


def test_place_legend_is_outside():
    _, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="x")
    leg = pf.place_legend(ax, ncol=2)
    assert leg is not None
    assert ax.get_legend() is not None
    plt.close("all")


def test_place_legend_none_without_labels():
    _, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])  # no label
    assert pf.place_legend(ax) is None
    plt.close("all")


def test_energy_level_labels_applied():
    fields = np.linspace(0, 100, 5)
    energies = np.tile(np.arange(3.0), (5, 1))
    labels = [r"$E_1$", r"$E_2$", r"$E_3$"]
    _, ax = plt.subplots()
    pf.plot_energy_levels(fields, energies, ax=ax, labels=labels,
                          colors=["dodgerblue", "chocolate", "darkgoldenrod"])
    assert ax.get_legend_handles_labels()[1] == labels
    plt.close("all")


def test_pl_vs_b_per_curve_styling():
    fields = np.linspace(0, 100, 5)
    curves = [np.ones(5), 2 * np.ones(5)]
    _, ax = plt.subplots()
    pf.plot_pl_vs_b(fields, curves, labels=["a", "b"], ax=ax,
                    colors=["dodgerblue", "chocolate"], linestyles=["-", "--"])
    styles = [ln.get_linestyle() for ln in ax.get_lines()]
    assert styles == ["-", "--"]
    plt.close("all")


def test_odmr_contrast_plot_synthetic():
    freqs = np.linspace(2700, 3000, 20)
    data = {"mw_frequencies": freqs, "field": 100.0,
            "spectra": {"no-HF": np.cos(freqs / 50.0)},
            "s0": {"no-HF": 1.0}, "s1": {"no-HF": 0.2}}
    _close(E.plot_odmr_contrast_result(data, save_as=None))


def test_odmr_displaced_plot_synthetic():
    freqs = np.linspace(2700, 3000, 20)
    data = {"mw_frequencies": freqs, "field": 100.0,
            "spectra": {"no-HF": np.cos(freqs / 50.0), "Doherty": np.sin(freqs / 50.0)}}
    _close(E.plot_odmr_displaced_result(data, save_as=None))


def test_pl_contrast_difference_formula():
    t = np.linspace(0, 5, 30)
    labels = [r"$|0\rangle$", r"$mid$", r"$|1\rangle$"]
    pl0, pl1 = np.full_like(t, 2.0), np.full_like(t, 0.5)
    data = {"times": t, "labels": labels,
            "prepared": {labels[0]: pl0, labels[2]: pl1}, "model": "no-HF", "field": 100.0}
    # reference contrast = pl0/max(pl0) - pl1/max(pl0) = 1 - 0.25 = 0.75 here
    fig = E.plot_pl_contrast_result(data, save_as=None)
    assert np.allclose(pl0 / np.max(pl0) - pl1 / np.max(pl0), 0.75)
    assert abs(data["max_contrast"] - 75.0) < 1e-6
    assert len(fig.axes[0].lines) == 3  # two profiles + difference (plots.ipynb Cell 102/107)
    _close(fig)


def test_odmr_fit_recovers_zeeman_centers():
    from core import protocols as P
    from core.utils import lorent
    freqs = np.linspace(2700.0, 3040.0, 80)
    field = 50.0
    c1, c2 = P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field
    sig = 1.0 + lorent(freqs, c1, 8.0, 30.0, 0.0) + lorent(freqs, c2, 8.0, 30.0, 0.0)
    data = {"mw_frequencies": freqs, "field": field, "spectra": {"no-HF": sig}, "pulsed": False}
    fig, fits = E.plot_odmr_fit_result(data, "no-HF", save_as=None)
    assert {"p1_lorent", "p1_gauss", "p2_lorent", "p2_gauss"} <= set(fits)
    assert abs(fits["p1_lorent"]["x0"][0] - c1) < 5.0
    assert abs(fits["p2_lorent"]["x0"][0] - c2) < 5.0
    _close(fig)


def test_fit_comparison_table_markdown():
    from examples.protocol_runs.tables import _param_meaning, fit_comparison_table_markdown
    rows = [("no-HF", "B (G)", "applied field", "100", "99 ± 1"),
            ("Doherty", r"$T_2$ ($\mu$s)", "decay time", "—", "3 ± 0.2")]
    md = fit_comparison_table_markdown("Ramsey — expected vs fitted", rows)
    assert "Physical meaning" in md and "Expected" in md and "Calculated" in md
    assert "no-HF" in md and "Doherty" in md and "99 ± 1" in md and "applied field" in md
    assert _param_meaning("damp_cos", "tau") and _param_meaning("lorent", "x0")
    assert _param_meaning("nope", "nope") == "—"


def test_snr_plot_with_history_synthetic():
    g = np.linspace(0.5, 4.0, 5)
    data = {"readtimes": g, "snr_readtime": g, "readout_pumps": g, "snr_readout": g,
            "rabis": g, "snr_rabi": g, "init_pumps": g, "snr_init": g,
            "optimum": {"readtime": 2.0, "readout_pump": 2.0, "rabi": 2.0, "init_pump": 2.0},
            "history": [{"_value": 1.0}, {"_value": 2.0}, {"_value": 2.0}],
            "converged": True, "method": "coordinate"}
    _close(E.plot_snr_result(data, save_as=None))


# --------------------------------------------------------------------------- fit helpers


def test_fringe_frequency_guess_recovers_sine():
    t = np.linspace(0, 10, 400)
    f0 = 1.3  # cycles / us
    om = _fringe_frequency_guess(t, np.cos(2 * np.pi * f0 * t))
    assert om is not None
    assert abs(om / (2 * np.pi) - f0) < 0.1


def test_decay_time_guess_envelope():
    t = np.linspace(0, 10, 400)
    tau = _decay_time_guess(t, np.exp(-t / 2.0) + 0.0)
    assert 1.0 < tau < 3.5


def test_plot_ramsey_hyperfine_reports_b():
    from core.constants import MU_E
    t = np.linspace(0.05, 8.0, 300)
    f0 = 0.5  # MHz fringe -> B = f0 / MU_E
    signal = np.exp(-t / 3.0) * np.cos(2 * np.pi * f0 * t) + 0.1
    _, fitted = pf.plot_ramsey(t, signal, field=f0 / MU_E, rabi=15.0,
                               has_hyperfine=True, ax=plt.subplots()[1])
    assert fitted is not None
    assert {"B_fit", "f_res", "om", "tau"} <= set(fitted)
    assert abs(fitted["f_res"][0] - f0) < 0.1
    plt.close("all")


def test_plot_spin_echo_best_fit_synthetic():
    t = np.linspace(0.05, 5.0, 40)
    data = {"echo_times": t, "field": 0.0, "signals": {"no-HF": np.exp(-t / 2.0) + 0.1}}
    fig, fits = E.plot_spin_echo_result(data, fit=True, save_as=None)
    assert {"model", "r2", "params"} <= set(fits["no-HF"])
    assert "tau" in fits["no-HF"]["params"]
    _close(fig)


def test_best_fit_ranks_damped_cosine_first():
    from core.plot_funcs import best_fit
    from core.utils import damp_cos, expo
    t = np.linspace(0.05, 8.0, 200)
    y = np.exp(-t / 3.0) * np.cos(2 * np.pi * 0.5 * t) + 0.1
    cands = [("damp_cos", damp_cos, ["A", "om", "phi", "tau", "D"],
              [1.0, 2 * np.pi * 0.5, np.pi / 2, 3.0, 0.1]),
             ("expo", expo, ["A", "tau", "D"], [1.0, 3.0, 0.1])]
    ranked = best_fit(t, y, cands)
    assert ranked[0]["name"] == "damp_cos"
    assert ranked[0]["r2"] > 0.99
    assert ranked[0]["chi2_red"] <= ranked[-1]["chi2_red"]


def test_beat2_stretched_exp_shapes():
    from core.utils import beat2, stretched_exp
    x = np.linspace(0.0, 5.0, 12)
    assert beat2(x, 1.0, 2.0, 1.0, 3.0, 0.0).shape == x.shape
    assert stretched_exp(x, 1.0, 2.0, 1.5, 0.0).shape == x.shape


def _ramsey_synth(field, f_mhz, has_hf=True, model="Doherty"):
    t = np.linspace(0.05, 8.0, 200)
    y = np.exp(-t / 3.0) * np.cos(2 * np.pi * f_mhz * t) + 0.1
    return {"free_times": t, "field": field, "rabi": 15.0,
            "signals": {model: {"signal": y, "has_hyperfine": has_hf}}}


def test_plot_ramsey_best_fits_two_plus_taylor():
    data = _ramsey_synth(0.0, 0.5)
    fig, ranked = E.plot_ramsey_best_fits_result(data, "Doherty", save_as=None)
    assert ranked and all({"name", "r2", "chi2_red", "params"} <= set(r) for r in ranked)
    assert ranked[0]["r2"] > 0.9  # an oscillatory model fits the synthetic fringe well
    assert len(fig.axes) == 3  # default top_n=2 best fits + a polynomial (Taylor) panel
    assert any("drive" in t.get_text() for t in fig.texts)  # drive frequency surfaced in the title
    _close(fig)


def test_ramsey_field_comparison_summary():
    zero = _ramsey_synth(0.0, 0.5)
    field = _ramsey_synth(100.0, 0.9)
    fig, summary = E.plot_ramsey_field_comparison_result(zero, field, "Doherty", save_as=None)
    assert {"f_zero", "f_field", "delta_f", "B_inferred", "field"} <= set(summary)
    assert abs(summary["delta_f"] - 0.4) < 0.2  # 0.9 - 0.5 MHz from the FFT peaks
    _close(fig)


def test_show_tables_run():
    pytest.importorskip("IPython")
    ranked = [{"name": "expo", "func": None, "param_names": ["A", "tau", "D"],
               "params": {"A": (1.0, 0.1), "tau": (1.5, 0.2), "D": (0.1, 0.01)},
               "popt": None, "r2": 0.99, "chi2_red": 0.01}]
    data = {"field": 0.0, "rabi": 15.0,
            "signals": {"no-HF": {"signal": np.zeros(5), "has_hyperfine": False}}}
    E.show_ramsey_fit_table(data, "no-HF", ranked)
    E.show_spin_echo_fit_table(data, "no-HF", ranked)
    E.show_spin_echo_table({"field": 0.0},
                           {"no-HF": {"model": "expo", "r2": 0.99, "params": {"tau": (1.5, 0.2)}}})


def test_plot_spin_echo_best_fits():
    t = np.linspace(0.05, 5.0, 40)
    data = {"echo_times": t, "field": 0.0, "signals": {"no-HF": np.exp(-t / 2.0) + 0.1}}
    fig, ranked = E.plot_spin_echo_best_fits_result(data, "no-HF", save_as=None)
    assert ranked and {"name", "r2", "chi2_red", "params"} <= set(ranked[0])
    assert len(fig.axes) == 3  # default top_n=2 best fits + a polynomial (Taylor) panel
    assert any("drive" in t.get_text() for t in fig.texts)
    _close(fig)


def test_ramsey_field_sweep_inference():
    zero = _ramsey_synth(0.0, 0.3)
    field_datas = {90.0: _ramsey_synth(90.0, 0.5), 506.0: _ramsey_synth(506.0, 0.9)}
    fig, summary = E.plot_ramsey_field_sweep_result(zero, field_datas, "Doherty", save_as=None)
    assert {"slope", "slope_over_mu_e", "f0", "slope_peak", "slope_area",
            "per_field"} <= set(summary)
    assert len(summary["per_field"]) == 3
    assert {"field", "f_fft", "f_fit", "f_peakdiff", "area_diff",
            "B_from_slope", "B_from_peakfreq", "B_from_diff", "B_expected"} <= set(
        summary["per_field"][0])
    assert len(fig.axes) >= 6  # 2x3 grid (+ a twin axis on the Δ-spectrum-vs-B panel)
    pytest.importorskip("IPython")
    E.show_ramsey_field_table(summary, "Doherty")
    _close(fig)


def test_spectrum_difference_metrics():
    from core.plot_funcs import spectrum_difference
    t = np.linspace(0.0, 10.0, 400)
    y0 = np.cos(2 * np.pi * 0.5 * t)
    y1 = y0 + 0.3 * np.cos(2 * np.pi * 1.5 * t)  # add a 1.5 MHz side-tone
    d = spectrum_difference(t, y0, y1)
    assert d is not None and d["area_diff"] > 0
    assert abs(abs(d["f_peakdiff"]) - 1.5) < 0.1  # difference peaks at the added tone
    same = spectrum_difference(t, y0, y0)
    assert same["area_diff"] < 1e-6
    assert spectrum_difference(t, y0, y0[:-1]) is None  # length mismatch


def test_show_ramsey_comparison_table():
    pytest.importorskip("IPython")
    zero = _ramsey_synth(0.0, 0.5)
    field = _ramsey_synth(100.0, 0.9)
    _, cmp = E.plot_ramsey_field_comparison_result(zero, field, "Doherty", save_as=None)
    assert {"f_peakdiff", "area_diff"} <= set(cmp)
    E.show_ramsey_comparison_table(cmp)


def test_spin_echo_field_sweep_inference():
    t = np.linspace(0.05, 5.0, 40)
    zero = {"echo_times": t, "field": 0.0, "signals": {"no-HF": np.exp(-t / 2.0) + 0.1}}
    fd = {90.0: {"echo_times": t, "field": 90.0, "signals": {"no-HF": np.exp(-t / 1.8) + 0.1}}}
    fig, summary = E.plot_spin_echo_field_sweep_result(zero, fd, "no-HF", save_as=None)
    assert "per_field" in summary and "tau" in summary["per_field"][0]
    pytest.importorskip("IPython")
    E.show_spin_echo_field_table(summary, "no-HF")
    _close(fig)


def test_show_odmr_field_table_infers_b():
    pytest.importorskip("IPython")
    from core import protocols as P
    field = 50.0
    c1, c2 = P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field
    fits = {"p1_lorent": {"x0": (c1, 0.1)}, "p2_lorent": {"x0": (c2, 0.1)},
            "p1_gauss": {"mu": (c1, 0.1)}, "p2_gauss": {"mu": (c2, 0.1)}}
    # B = (c2 - c1)/(2*MU_E) = field; just assert it runs and the helper computes it
    from examples.protocol_runs.tables import _num
    assert abs(float(_num((c2 - c1) / (2 * P.MU_E))) - field) < 1e-6
    E.show_odmr_field_table(field, fits)


def test_ramsey_contrast_signal_formula():
    sig = np.array([0.2, 0.6, 1.0])
    out = pf.ramsey_contrast_signal(sig, s0=1.0, s1=0.2)
    assert np.allclose(out, np.array([0.0, 0.5, 1.0]))


def test_taylor_fit_reduces_residual():
    from core.utils import taylor_fit
    t = np.linspace(0.0, 4.0, 200)
    y = np.exp(-t / 2.0) * np.cos(2 * np.pi * 0.4 * t) + 0.1
    coeffs, poly = taylor_fit(t, y, degree=8)
    assert len(coeffs) == 9  # degree 8 -> 9 coefficients
    ss_poly = float(np.sum((y - poly(t)) ** 2))
    ss_const = float(np.sum((y - np.mean(y)) ** 2))
    assert ss_poly < ss_const  # the polynomial beats a flat line


def test_odmr_frequency_sweep_es_windows():
    from core.constants import D_ES, MU_E
    from core.protocols import odmr_frequency_sweep
    field = 506.0
    base = odmr_frequency_sweep(field, n_points=None)
    es = odmr_frequency_sweep(field, n_points=None, es_windows=True)
    # identical when es_windows is off
    assert np.array_equal(base, odmr_frequency_sweep(field, n_points=None, es_windows=False))
    assert es.size <= 300 and base.size <= 300
    # dense 1 MHz points appear around the positive ES resonance D_ES + MU_E*field (~2837 MHz)
    c = D_ES + MU_E * field
    near = es[(es >= c - 30) & (es <= c + 30)]
    assert near.size > 30 and near.size > base[(base >= c - 30) & (base <= c + 30)].size


def test_integrate_readout_window():
    t = np.linspace(0.0, 6.0, 600)
    trace = np.exp(-t / 1.0) + 0.05  # decaying readout PL
    full = E.integrate_readout(trace, t, None)
    win = E.integrate_readout(trace, t, 1.0)
    assert 0 < win < full  # a shorter window integrates less of the trace


# --------------------------------------------------------------------------- optimizers


def _quadratic(readtime, readout_pump, rabi, init_pump):
    # concave, separable; maximum at (2, 3, 12, 3)
    return -((readtime - 2) ** 2 + (readout_pump - 3) ** 2
             + (rabi - 12) ** 2 + (init_pump - 3) ** 2)


def test_coordinate_ascent_finds_grid_optimum():
    grids = {"readtime": np.linspace(0, 4, 9), "readout_pump": np.linspace(0, 6, 13),
             "rabi": np.linspace(4, 22, 19), "init_pump": np.linspace(0, 6, 13)}
    res = coordinate_ascent(_quadratic, grids, max_iters=5, tol=1e-9)
    opt = res["optimum"]
    assert res["history"]
    assert abs(opt["readtime"] - 2) < 1e-6
    assert abs(opt["rabi"] - 12) < 1e-6
    assert res["converged"]


def test_torch_finite_diff_optional():
    pytest.importorskip("torch")
    bounds = {"readtime": (0.0, 4.0), "readout_pump": (0.0, 6.0),
              "rabi": (4.0, 22.0), "init_pump": (0.0, 6.0)}
    x0 = {"readtime": 0.5, "readout_pump": 0.5, "rabi": 6.0, "init_pump": 0.5}
    res = torch_finite_diff(_quadratic, x0, bounds, lr=0.5, max_iters=200, tol=1e-8)
    assert res["history"]
    assert abs(res["optimum"]["rabi"] - 12) < 0.5


# --------------------------------------------------------------------------- minimal qutip wiring


def test_energy_levels_and_table():
    data = E.compute_energy_levels(np.linspace(0.0, 1500.0, 6), model="no-HF")
    assert data["energies_gs"].shape == (6, 3)
    md = E.state_table_markdown(data)
    assert md.startswith("| B (G)") and r"$E_{1}$" in md
    assert r"\|" in md  # ket pipes escaped for Markdown
    _close(E.plot_energy_levels_result(data, save_as=None))


def test_photoluminescence_wiring():
    pl = E.compute_photoluminescence(np.linspace(0.5, 3.0, 2), laser_time=3.0)
    assert pl["pl"].shape[1] == 2
    _close(E.plot_pl_result(pl, save_as=None))

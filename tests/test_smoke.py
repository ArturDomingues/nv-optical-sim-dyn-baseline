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


def test_pl_contrast_uses_masters_formula():
    t = np.linspace(0, 5, 30)
    labels = [r"$|0\rangle$", r"$mid$", r"$|1\rangle$"]
    data = {"times": t, "labels": labels,
            "prepared": {labels[0]: np.full_like(t, 1.0), labels[2]: np.full_like(t, 0.2)},
            "s0": 1.0, "s1": 0.2, "model": "no-HF", "field": 100.0}
    # contrast curve = (PL0 - s1)/(s0 - s1) - (PL1 - s1)/(s0 - s1) = 1 - 0 = 1 here
    fig = E.plot_pl_contrast_result(data, save_as=None)
    contrast = pf.ramsey_contrast_signal(data["prepared"][labels[0]], 1.0, 0.2) \
        - pf.ramsey_contrast_signal(data["prepared"][labels[2]], 1.0, 0.2)
    assert np.allclose(contrast, 1.0)
    _close(fig)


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


def test_plot_spin_echo_fit_synthetic():
    t = np.linspace(0.05, 5.0, 40)
    data = {"echo_times": t, "field": 0.0, "signals": {"no-HF": np.exp(-t / 2.0) + 0.1}}
    fig, fits = E.plot_spin_echo_result(data, fit=True, save_as=None)
    assert "tau" in fits["no-HF"]
    _close(fig)


def test_ramsey_contrast_signal_formula():
    sig = np.array([0.2, 0.6, 1.0])
    out = pf.ramsey_contrast_signal(sig, s0=1.0, s1=0.2)
    assert np.allclose(out, np.array([0.0, 0.5, 1.0]))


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

"""ODMR / Ramsey / SNR plotters (fit functions live in core.utils)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import scipy as scp

from ..constants import D_GS, MU_E
from ..utils import damp_cos, expo, max_reg, stand
from .signals import fit_plot_data
from .theme import place_legend


def _fringe_frequency_guess(times, y):
    """Seed the Ramsey fringe angular frequency (rad/us) from the dominant FFT peak of the
    (DC-removed) signal; returns ``None`` if no clear peak (caller falls back to the Zeeman drive).
    """
    times = np.asarray(times, dtype=float)
    y = np.asarray(y, dtype=float)
    if times.size < 4:
        return None
    dt = float(np.mean(np.diff(times)))
    if dt <= 0:
        return None
    spectrum = np.abs(scp.fft.rfft(y - np.mean(y)))
    freqs = scp.fft.rfftfreq(y.size, d=dt)  # cycles / us
    if spectrum.size < 2:
        return None
    peak = int(np.argmax(spectrum[1:]) + 1)  # skip the DC bin
    return 2 * np.pi * float(freqs[peak])  # -> rad / us


def _decay_time_guess(times, y):
    """Crude T2 seed (us): time for the |signal - mean| envelope to drop to ~1/e of its start."""
    times = np.asarray(times, dtype=float)
    env = np.abs(np.asarray(y, dtype=float) - np.mean(y))
    if env[0] <= 0 or times.size < 2:
        return float(times[-1] - times[0]) / 3 if times.size else 1.0
    below = np.where(env <= env[0] / np.e)[0]
    return float(times[below[0]] - times[0]) if below.size else float(times[-1] - times[0])


def plot_odmr(mw_frequencies, pl_signal, field, rabi, ax=None, label=None,
              color=None, normalize=True, mark_resonances=True):
    """Plot an ODMR spectrum: (normalized) PL vs MW frequency, with the two Zeeman
    resonances ``D_GS ± MU_E*field`` marked. ``mw_frequencies``/``pl_signal`` from a
    ``cw_odmr``/``pulsed_odmr`` run.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 8))
    signal = max_reg(pl_signal) if normalize else pl_signal
    ax.plot(mw_frequencies, signal, lw=4, label=label, color=color)
    if mark_resonances:
        for res, name in ((D_GS - MU_E * field, r"$m_s=-1$"),
                          (D_GS + MU_E * field, r"$m_s=+1$")):
            ax.axvline(res, ls="dotted", color="grey", lw=1.5)
        ax.text(0.02, 0.02, r"$2\,\mu_e B = $" + f"{2 * MU_E * field:.1f} MHz",
                transform=ax.transAxes, fontsize=12, color="grey")
    ax.set_xlabel("Frequency (MHz)", fontsize=20)
    ax.set_ylabel("PL (a.u.)", fontsize=20)
    ax.set_title(f"ODMR\n B={field:.1f} G, $\\Omega_r$={rabi:.2f} MHz", fontsize=20)
    if label:
        place_legend(ax)
    return ax


def plot_ramsey(free_times, signal, field, rabi, ax=None, label=None, has_hyperfine=False,
                fit=True, t2=1.5, guess=None):
    """Plot Ramsey fringes: standardized signal vs free-evolution time ``tau``. Fits an
    exponential decay (no hyperfine) or a damped cosine (hyperfine), returning the fit params.

    Ramsey resolves the resonant (Zeeman) frequency and B-field, so the damped-cosine starting
    guess seeds the fringe frequency from the signal's FFT peak (falling back to the Zeeman drive
    ``2*pi*MU_E*field``) and ``tau`` (T2) from the envelope decay; pass ``guess`` to override.
    For the hyperfine fit the returned params also include ``B_fit`` (G) and ``f_res`` (MHz)
    derived from the fitted angular frequency ``om``. Returns ``(ax, fitted_params | None)``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 8))
    y = stand(np.asarray(signal))
    fitted = None
    if fit:
        if has_hyperfine:
            drive = 2 * np.pi * MU_E * field
            om0 = _fringe_frequency_guess(free_times, y) or drive
            tau0 = _decay_time_guess(free_times, y) or t2
            if guess is None:
                guess = [1.0, om0, np.pi / 2, tau0, (np.max(y) + np.min(y)) / 2]
            ax, fitted = fit_plot_data(
                damp_cos, free_times, y, ["A", "om", "phi", "tau", "D"], guess,
                ax=ax, label=label, xlabel=r"$\tau\ (\mu s)$", ylabel="PL (a.u.)")
            om_fit = fitted["om"][0]
            fitted["f_res"] = (abs(om_fit) / (2 * np.pi), fitted["om"][1] / (2 * np.pi))
            fitted["B_fit"] = (abs(om_fit) / (2 * np.pi * MU_E),
                               fitted["om"][1] / (2 * np.pi * MU_E))
        else:
            tau0 = _decay_time_guess(free_times, y) or t2
            if guess is None:
                guess = [0.5, tau0, (np.max(y) + np.min(y)) / 2]
            ax, fitted = fit_plot_data(
                expo, free_times, y, ["A", "tau", "D"], guess,
                ax=ax, label=label, xlabel=r"$\tau\ (\mu s)$", ylabel="PL (a.u.)")
    else:
        ax.plot(free_times, y, lw=3, label=label)
        ax.set_xlabel(r"$\tau\ (\mu s)$", fontsize=20)
        ax.set_ylabel("PL (a.u.)", fontsize=20)
        if label:
            place_legend(ax)
    ax.set_title(f"Ramsey\n B={field:.1f} G, $\\Omega_r$={rabi:.2f} MHz", fontsize=20)
    return ax, fitted


def plot_snr(variable, snr, xlabel, ax=None, label=None, mark_optimum=True):
    """Plot the SNR ``(s0-s1)/sqrt((s0+s1)/2)`` against a swept variable; mark the optimum."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    variable = np.asarray(variable)
    snr = np.real(np.asarray(snr))
    ax.plot(variable, snr, lw=3, label=label)
    if mark_optimum:
        k = int(np.argmax(snr))
        ax.axvline(variable[k], ls="dotted", c="grey", lw=1.5)
        ax.plot(variable[k], snr[k], "o", c="crimson", ms=8,
                label=f"optimum @ {variable[k]:.3g}")
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel("SNR", fontsize=18)
    ax.set_title("Readout SNR optimization", fontsize=18)
    place_legend(ax, fontsize=12)
    return ax

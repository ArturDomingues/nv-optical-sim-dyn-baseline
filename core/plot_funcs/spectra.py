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


def complex_spectrum(t, y):
    """Full complex FFT of ``y(t)`` on a centered frequency axis (same convention as
    :func:`plot_fft`): returns ``(f, F)`` with ``F = fftshift(fft(y))`` and
    ``f = fftshift(fftfreq(N, dt))`` in cycles per unit of ``t``."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    spectrum = scp.fft.fftshift(scp.fft.fft(y))
    freqs = scp.fft.fftshift(scp.fft.fftfreq(t.shape[-1], d=t[1] - t[0]))
    return freqs, spectrum


def spectrum_difference(t, y0, y1):
    """Difference of the full complex spectra of two equally-sampled signals ``y1 - y0``.

    Single-peak subtraction misses how a field reshapes the spectrum (side-lobe broadening, Re vs Im
    behaving differently) when the dominant peak does not move. This returns the per-frequency
    differences and two summary metrics. ``None`` if the signals are not the same length.

    Returns a dict with ``f``, ``d_re``/``d_im`` (real/imag part differences), ``d_mag``
    (``|F1|-|F0|``), ``d_complex_abs`` (``|F1-F0|``); the detected difference peaks on the
    non-negative axis ``peaks_f``/``peaks_h`` (sorted by height); the dominant-peak frequency and
    height ``f_peakdiff``/``h_peakdiff``; the frequency of the strongest ``ΔRe``/``ΔIm`` feature
    ``re_peak_f``/``im_peak_f``; and ``area_diff`` (``∫|F1-F0| df`` — total spectral change).
    """
    from scipy.signal import find_peaks

    y0 = np.asarray(y0, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    if y0.shape != y1.shape:
        return None
    freqs, spec0 = complex_spectrum(t, y0)
    _, spec1 = complex_spectrum(t, y1)
    d_re = np.real(spec1) - np.real(spec0)
    d_im = np.imag(spec1) - np.imag(spec0)
    d_complex_abs = np.abs(spec1 - spec0)
    pos = freqs >= 0
    fpos, mpos = freqs[pos], d_complex_abs[pos]

    if fpos.size and np.any(mpos > 0):
        idx, _ = find_peaks(mpos)
        if idx.size:
            order = np.argsort(mpos[idx])[::-1]
            peaks_f, peaks_h = fpos[idx][order], mpos[idx][order]
        else:  # monotonic / too short for find_peaks -> fall back to the global argmax
            j = int(np.argmax(mpos))
            peaks_f, peaks_h = np.array([fpos[j]]), np.array([mpos[j]])
        f_peakdiff, h_peakdiff = float(peaks_f[0]), float(peaks_h[0])
    else:
        peaks_f, peaks_h = np.array([]), np.array([])
        f_peakdiff, h_peakdiff = float("nan"), float("nan")

    def _abs_peak_f(arr):
        a = np.abs(arr)[pos]
        return float(fpos[np.argmax(a)]) if a.size and np.any(a > 0) else float("nan")

    return {
        "f": freqs, "d_re": d_re, "d_im": d_im,
        "d_mag": np.abs(spec1) - np.abs(spec0), "d_complex_abs": d_complex_abs,
        "peaks_f": peaks_f, "peaks_h": peaks_h,
        "f_peakdiff": f_peakdiff, "h_peakdiff": h_peakdiff,
        "re_peak_f": _abs_peak_f(d_re), "im_peak_f": _abs_peak_f(d_im),
        "area_diff": float(scp.integrate.trapezoid(d_complex_abs, freqs)),
    }


def plot_odmr(mw_frequencies, pl_signal, field, rabi, ax=None, label=None,
              color=None, normalize=True, mark_resonances=True):
    """Plot an ODMR spectrum: (normalized) PL vs MW frequency, with the two Zeeman
    resonances ``D_GS ± MU_E*field`` marked. ``mw_frequencies``/``pl_signal`` from a
    ``cw_odmr``/``pulsed_odmr`` run.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 8))
    signal = max_reg(pl_signal) if normalize else pl_signal
    ax.plot(mw_frequencies, signal, lw=3, label=label, color=color)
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
    exponential decay (no hyperfine, retracked drive: detuning ~ 0) or a damped cosine
    (hyperfine), returning the fit params.

    The fringe oscillates at the drive-transition **detuning** (Ramsey 1950; Krantz 2019,
    Eq. (44)). Under the package convention (the README section "Units convention") the fitted
    angular frequency ``om`` (rad/us) numerically equals the physical detuning in constant
    units (MHz), and the observable fringe is ``om/2pi`` MHz. The hyperfine fit therefore
    also returns ``f_fringe`` (MHz, as read off an FFT), ``detuning`` (constant units) and
    ``B_fixed_drive`` = ``|om|/MU_E`` (G) — the field estimate that is only meaningful when
    the drive is *fixed* at the zero-field resonance, not retracked per field.
    Returns ``(ax, fitted_params | None)``.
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
            om_fit, om_err = fitted["om"]
            fitted["f_fringe"] = (abs(om_fit) / (2 * np.pi), om_err / (2 * np.pi))
            fitted["detuning"] = (abs(om_fit), om_err)
            fitted["B_fixed_drive"] = (abs(om_fit) / MU_E, om_err / MU_E)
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

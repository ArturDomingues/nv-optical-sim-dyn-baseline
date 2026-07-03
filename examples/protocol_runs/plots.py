"""Plot wrappers: build a figure, dual-theme save, return the dark figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import core.plot_funcs as pf
from core import protocols as P
from core.constants import A_GS, A_PAR, T2_GS
from core.plot_funcs.spectra import (
    _decay_time_guess,
    _fringe_frequency_guess,
    spectrum_difference,
)
from core.utils import (
    beat2,
    damp_cos,
    damp_sin,
    expo,
    gen_gauss,
    lorent,
    max_reg,
    stand,
    stretched_exp,
    taylor_fit,
)

from ._infra import MODELS, save_both_themes
from .compute import integrate_readout

# Masters per-level palette (plots.ipynb cells 34/36/38): GS uses the first 3 hues, ES the next 3.
_LEVEL_PALETTE = ["dodgerblue", "chocolate", "darkgoldenrod", "mediumpurple",
                  "mediumseagreen", "lightskyblue", "magenta", "forestgreen"]


def _energy_level_styles(has_hf: bool, manifold: str):
    """Per-level (colors, linestyles, alphas) for an energy panel, matching the masters scheme.

    no-HF: 3 distinct solid hues per manifold. HF: 6 levels = 3 hyperfine pairs; the pair shares a
    hue, spin-down (even index) solid at alpha 0.55, spin-up (odd) dashed at alpha 1.0.
    """
    base = _LEVEL_PALETTE[0:3] if manifold == "GS" else _LEVEL_PALETTE[3:6]
    if not has_hf:
        return list(base), ["-", "-", "-"], [1.0, 1.0, 1.0]
    colors, lss, alphas = [], [], []
    for i in range(6):  # 3 pairs (down, up)
        colors.append(base[i // 2])
        lss.append("-" if i % 2 == 0 else "--")
        alphas.append(0.55 if i % 2 == 0 else 1.0)
    return colors, lss, alphas


def _energy_level_labels(has_hf: bool, manifold: str) -> list[str]:
    """Per-level LaTeX labels matching the dissertation / Tables: ``$E_1..E_3$`` (GS) /
    ``$E_4..E_6$`` (ES) for no-HF; ``$E_{i,\\downarrow}$`` / ``$E_{i,\\uparrow}$`` per hyperfine
    pair for the 14-level models (plots.ipynb:2032-2037)."""
    idx = (1, 2, 3) if manifold == "GS" else (4, 5, 6)
    if not has_hf:
        return [rf"$E_{{{i}}}$" for i in idx]
    labels = []
    for i in idx:
        labels.append(rf"$E_{{{i},\downarrow}}$")
        labels.append(rf"$E_{{{i},\uparrow}}$")
    return labels


def plot_energy_levels_result(data: dict, save_as: str | None = "energy_levels.png"):
    f, eg, ee = data["fields"], data["energies_gs"], data["energies_es"]
    zoom_gs, zoom_es = data.get("zoom_gs"), data.get("zoom_es")
    has_hf = MODELS.get(data.get("model", "no-HF"), (None, False))[1]
    gs_c, gs_ls, gs_a = _energy_level_styles(has_hf, "GS")
    es_c, es_ls, es_a = _energy_level_styles(has_hf, "ES")
    gs_lbl, es_lbl = _energy_level_labels(has_hf, "GS"), _energy_level_labels(has_hf, "ES")

    def build():
        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        for ax, energies, title, (c, ls, a, lbl, leg_title) in (
            (axes[0, 0], eg, "Ground states — full range", (gs_c, gs_ls, gs_a, gs_lbl, "GS")),
            (axes[0, 1], eg, "Ground states — zoom (GSLAC)", (gs_c, gs_ls, gs_a, gs_lbl, "GS")),
            (axes[1, 0], ee, "Excited states — full range", (es_c, es_ls, es_a, es_lbl, "ES")),
            (axes[1, 1], ee, "Excited states — zoom (ESLAC / ISC region)",
             (es_c, es_ls, es_a, es_lbl, "ES")),
        ):
            pf.plot_energy_levels(f, energies, manifold="", ax=ax,
                                  colors=c, linestyles=ls, alphas=a, labels=lbl)
            ax.set_title(title, fontsize=14)
            ax.legend(loc="best", frameon=False, fontsize=11, ncol=2, title=leg_title)
        for ax, zoom in ((axes[0, 1], zoom_gs), (axes[1, 1], zoom_es)):
            if not zoom:
                continue
            ax.set_xlim(zoom[0] - zoom[1], zoom[0] + zoom[1])
            if len(zoom) >= 3:  # tight y-window about the crossing (~0 MHz)
                ax.set_ylim(-zoom[2], zoom[2])
        fig.suptitle(f"{data.get('model', '')} NV energy levels vs B", fontsize=17)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_energy_levels_angle_result(data: dict, angle_deg: float,
                                    save_as: str | None = "energy_levels_angle.png"):
    """Full-range GS|ES eigen-energies vs field for a single B orientation (``angle_deg`` =
    angle of B to the NV axis). Used by the angle-sweep section of the Energy-Levels tutorial."""
    f, eg, ee = data["fields"], data["energies_gs"], data["energies_es"]
    has_hf = MODELS.get(data.get("model", "no-HF"), (None, False))[1]
    gs_c, gs_ls, gs_a = _energy_level_styles(has_hf, "GS")
    es_c, es_ls, es_a = _energy_level_styles(has_hf, "ES")
    gs_lbl, es_lbl = _energy_level_labels(has_hf, "GS"), _energy_level_labels(has_hf, "ES")

    def build():
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        pf.plot_energy_levels(f, eg, manifold="", ax=axes[0],
                              colors=gs_c, linestyles=gs_ls, alphas=gs_a, labels=gs_lbl)
        pf.plot_energy_levels(f, ee, manifold="", ax=axes[1],
                              colors=es_c, linestyles=es_ls, alphas=es_a, labels=es_lbl)
        axes[0].set_title("Ground states", fontsize=14)
        axes[1].set_title("Excited states", fontsize=14)
        axes[0].legend(loc="best", frameon=False, fontsize=11, ncol=2, title="GS")
        axes[1].legend(loc="best", frameon=False, fontsize=11, ncol=2, title="ES")
        fig.suptitle(f"{data.get('model', '')} NV energy levels vs B "
                     rf"($\theta={angle_deg:g}^\circ$)", fontsize=17)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_populations_result(data: dict, save_as: str | None = "populations.png"):
    def build():
        return pf.plot_popul(data["populations"], data["times"], data["tis"], data["tfs"],
                             show=False)
    return save_both_themes(build, save_as) if save_as else build()


def plot_populations_comparison_result(data_a: dict, data_b: dict, name_a="7", name_b="14",
                                       save_as: str | None = "populations_comparison.png"):
    def build():
        return pf.plot_popul_comp(
            data_a["populations"], data_a["times"], data_a["tis"], data_a["tfs"],
            data_b["populations"], data_b["times"], data_b["tis"], data_b["tfs"],
            name_1=name_a, name_2=name_b, show=False)
    return save_both_themes(build, save_as) if save_as else build()


def plot_populations_rates_result(data: dict, save_as: str | None = "populations_rates.png"):
    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        for label, pl in data["curves"].items():
            ax.plot(data["times"], np.real(pl), lw=3, label=label)
        ax.set_xlabel(r"Time ($\mu$s)", fontsize=18)
        ax.set_ylabel("PL (a.u.)", fontsize=18)
        ax.set_title(f"Readout vs transition-rate set K_S ({data['model']})", fontsize=15)
        pf.place_legend(ax, fontsize=11)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_populations_ks_result(data: dict, save_as: str | None = "populations_ks.png"):
    """Overlay population dynamics for every K_S set; the highlighted set is drawn in the per-state
    palette, the others greyed (masters plots.ipynb Cell 96 ``plot_regime``)."""
    times, per_k, hk = data["times"], data["per_k"], data["highlight_k"]
    markers = ["o", "s", "^", "v", "P", "X", "D", "*"]
    st = ["1", "2", "3", "4", "5", "6", "7", "c"]
    every = max(len(times) // 12, 1)

    def build():
        fig, ax = plt.subplots(figsize=(12, 7))
        for k, pops in per_k.items():
            mk = markers[k % len(markers)]
            for i, trace in enumerate(np.real(pops)):
                if k == hk:
                    ax.plot(times, trace, color=pf.theme_tune(_LEVEL_PALETTE[i]), lw=4,
                            marker=mk, markevery=every, ms=7,
                            label=rf"$K_{{{k + 1}}}$, $n_{{{st[i]}}}$")
                else:
                    ax.plot(times, trace, color="gray", lw=2.5, alpha=0.4, marker=mk,
                            markevery=every, ms=6, label=(rf"$K_{{{k + 1}}}$" if i == 0 else None))
        ax.set_xlabel(r"Time ($\mu$s)", fontsize=18)
        ax.set_ylabel("Population", fontsize=18)
        ax.set_title(f"Populations vs transition-rate set K_S ({data['model']}, "
                     rf"highlight $K_{{{hk + 1}}}$)", fontsize=14)
        ax.legend(ncol=2, fontsize=9, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_pl_result(data: dict, save_as: str | None = "photoluminescence.png"):
    def build():
        fig, ax = plt.subplots(figsize=(10, 6))
        pf.plot_photoluminescence(data["powers"], list(data["pl"]),
                                  labels=list(data["labels"]), ax=ax)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_pl_traces_result(data: dict, save_as: str | None = "pl_traces.png"):
    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        for label, pl in data["curves"].items():
            ax.plot(data["times"], np.real(pl), lw=3, label=label)
        ax.set_xlabel(r"Time ($\mu$s)", fontsize=18)
        ax.set_ylabel("PL (a.u.)", fontsize=18)
        ax.set_title(f"{data['weighting'].title()} PL traces "
                     f"(B={data['field']:.0f} G, init {data['init']})", fontsize=15)
        pf.place_legend(ax, fontsize=10)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_pl_preparations_result(data: dict, save_as: str | None = "pl_preparations.png"):
    """PL readout per spin preparation: pure (dashed) overlaid on prepared (solid), same per-state
    color (masters pure-vs-prepared; dissertation Fig 19)."""
    t, labels = data["times"], data["labels"]

    def build():
        fig, ax = plt.subplots(figsize=(12, 7))
        for i, lbl in enumerate(labels):
            color = pf.theme_tune(_LEVEL_PALETTE[i])
            ax.plot(t, data["prepared"][lbl], color=color, lw=3, label=f"prepared {lbl}")
            ax.plot(t, data["pure"][lbl], color=color, lw=3, ls="--", label=f"pure {lbl}")
        ax.set_xlabel(r"Time ($\mu$s)", fontsize=18)
        ax.set_ylabel("PL (a.u.)", fontsize=18)
        ax.set_title(f"PL: pure vs prepared ({data['model']}, B={data['field']:.0f} G, "
                     rf"$\Omega_r$={data['rabi']:.2f} MHz)", fontsize=14)
        pf.place_legend(ax, fontsize=11)
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_pl_contrast_result(data: dict, save_as: str | None = "pl_contrast.png"):
    """Prepared-readout contrast exactly as the reference notebook (plots.ipynb Cell 102 no-HF /
    Cell 107 HF): both prepared readout traces are normalized by the |0> peak and the contrast is
    the single difference curve ``PL_0/max(PL_0) - PL_1/max(PL_0)`` over the readout window.
    Stores ``max_contrast`` (percent) on ``data`` so the notebook can print it."""
    t, labels = data["times"], data["labels"]
    pl0 = np.real(np.asarray(data["prepared"][labels[0]]))
    pl1 = np.real(np.asarray(data["prepared"][labels[2]]))
    p0, p1 = pl0 / np.max(pl0), pl1 / np.max(pl0)
    contrast = p0 - p1
    data["max_contrast"] = float(100.0 * np.max(contrast))

    def build():
        fig, ax = plt.subplots(figsize=(12, 7))
        # ms=0 / ms=-1 normalized profiles + their difference, as plots.ipynb Cell 102/107.
        ax.plot(t, p0, color=pf.theme_tune("dodgerblue"), lw=3, label=f"init {labels[0]}")
        ax.plot(t, p1, color=pf.theme_tune("chocolate"), lw=3, label=f"init {labels[2]}")
        ax.plot(t, contrast, color=pf.theme_tune("forestgreen"), lw=3,
                label=rf"contrast (max {data['max_contrast']:.2f}%)")
        ax.set_xlabel(r"Time ($\mu$s)", fontsize=18)
        ax.set_ylabel(r"$PL/\max(PL_0)$", fontsize=18)
        ax.set_title(f"PL readout contrast ({data['model']}, B={data['field']:.0f} G)", fontsize=14)
        pf.place_legend(ax, fontsize=11)
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_odmr_contrast_result(data: dict, save_as: str | None = "odmr_contrast.png"):
    """Contrast-normalized ODMR per model: ``max_reg((flur - s1)/(s0 - s1))`` vs MW frequency,
    with the two Zeeman resonances marked (masters plots.ipynb:5177-5318). ``data`` from
    :func:`compute_odmr_contrast`."""
    field = data["field"]

    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        for label, signal in data["spectra"].items():
            contrast = max_reg((signal - data["s1"][label])
                               / (data["s0"][label] - data["s1"][label]))
            ax.plot(data["mw_frequencies"], contrast, lw=2, label=label)
        for res in (P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field):
            ax.axvline(res, ls="dotted", color="grey", lw=1.2)
        ax.set_xlabel("Frequency (MHz)", fontsize=18)
        ax.set_ylabel(r"$(S - s_1)/(s_0 - s_1)$", fontsize=18)
        ax.set_title(f"ODMR contrast, B={field:.0f} G", fontsize=15)
        pf.place_legend(ax, fontsize=11)
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_odmr_fit_result(data: dict, model_label: str, pulsed: bool | None = None,
                         save_as: str | None = "odmr_fit.png"):
    """Fit each Zeeman ODMR dip with a Lorentzian *and* a generalized Gaussian, overlaid on the
    ``max_reg``-normalized spectrum (reference plots.ipynb Cell 78). For ``B != 0`` the sweep is
    split at its midpoint into the lower (m_s=-1) and upper (m_s=+1) resonances and each is fitted
    separately; a single window is used at zero field. Reuses :func:`core.utils.lorent` /
    :func:`core.utils.gen_gauss` and :func:`pf.fit_plot_data` (no new heavy compute — operates on
    the cached :func:`compute_odmr` spectra). Returns ``(fig, fits)`` with ``fits`` keyed
    ``p1_lorent`` / ``p1_gauss`` / ``p2_lorent`` / ``p2_gauss``."""
    freqs = np.asarray(data["mw_frequencies"])
    field = data["field"]
    signal = max_reg(np.real(np.asarray(data["spectra"][model_label])))
    pulsed = data.get("pulsed", False) if pulsed is None else pulsed
    gam0 = 1.0 if pulsed else 10.0  # CW dips are broader than pulsed (reference guesses)
    if field != 0:
        size = len(freqs) // 2
        segments = [("p1", freqs[:size], signal[:size], P.D_GS - P.MU_E * field),
                    ("p2", freqs[size:], signal[size:], P.D_GS + P.MU_E * field)]
    else:
        segments = [("p1", freqs, signal, P.D_GS)]
    fits: dict = {}

    def build():
        fig, ax = plt.subplots(figsize=(12, 7))
        for peak, xseg, yseg, x0 in segments:
            _, fl = pf.fit_plot_data(lorent, xseg, yseg, ["x0", "gam", "A", "D"],
                                     [x0, gam0, 1.0, 1.0], ax=ax, label=f"{peak} Lorentzian")
            fits[f"{peak}_lorent"] = fl
            _, fg = pf.fit_plot_data(gen_gauss, xseg, yseg, ["mu", "alp", "bet", "A", "D"],
                                     [x0, 1.0, 0.5, 1.0, 1.0], ax=ax, label=f"{peak} Gaussian")
            fits[f"{peak}_gauss"] = fg
        for res in {seg[3] for seg in segments}:
            ax.axvline(res, ls="dotted", color="grey", lw=1.2)
        ax.set_xlabel("Frequency (MHz)", fontsize=18)
        ax.set_ylabel("normalized PL", fontsize=18)
        ax.set_title(f"ODMR dip fits ({model_label}, B={field:.0f} G)", fontsize=15)
        pf.place_legend(ax, fontsize=10)
        fig.tight_layout()
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, fits


def plot_odmr_result(data: dict, save_as: str | None = "odmr.png", title: str | None = None):
    """Overlapping ODMR spectra (no vertical offset) — the spectra are allowed to overlap here;
    use :func:`plot_odmr_displaced_result` for the spread-out companion view. ``title`` overrides the
    default axis title (useful to mark CW-only vs pulsed-only standalone figures or the model)."""
    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        first = True
        for label, signal in data["spectra"].items():
            pf.plot_odmr(data["mw_frequencies"], signal, data["field"], data.get("rabi", P.odmr_rabi),
                         ax=ax, label=label, mark_resonances=first)
            first = False
        if title is not None:
            ax.set_title(title, fontsize=16)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_odmr_displaced_result(data: dict, spread: float = 0.1,
                               save_as: str | None = "odmr_displaced.png"):
    """Same ODMR spectra as :func:`plot_odmr_result`, but each curve is shifted up by ``spread``
    so overlapping lines are visually separated (the dissertation marks this displacement with a
    disclaimer; here the un-displaced overlap is the primary figure)."""
    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        for i, (label, signal) in enumerate(data["spectra"].items()):
            pf.plot_odmr(data["mw_frequencies"], max_reg(signal) + i * spread,
                         data["field"], P.odmr_rabi, ax=ax, label=label,
                         normalize=False, mark_resonances=(i == 0))
        ax.set_title(f"ODMR (displaced by {spread:g} per curve)\n B={data['field']:.1f} G",
                     fontsize=16)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


_ODMR_MODEL_ORDER = ("Duarte", "Doherty", "no-HF")  # top -> bottom in displaced plots


def plot_odmr_cw_vs_pulsed_result(cw_data: dict, pulsed_data: dict, spread: float = 0.1,
                                  save_as: str | None = "odmr_cw_vs_pulsed.png"):
    """Overlay CW (dashed) vs pulsed (solid) ODMR per model, normalized PL vs MW frequency. Curves
    are displaced by ``spread`` **per model** (same model's CW + pulsed share a level), ordered
    Duarte / Doherty / no-HF top to bottom, so pulsed and CW of each model sit together (masters
    CW-vs-pulsed comparison; dissertation Figs 26-28)."""
    field = cw_data["field"]
    order = [m for m in _ODMR_MODEL_ORDER if m in cw_data["spectra"]]
    order += [m for m in cw_data["spectra"] if m not in order]

    def _norm(sig):
        sig = np.real(np.asarray(sig))
        m = np.max(sig)
        return sig / m if m != 0 else sig

    def build():
        fig, ax = plt.subplots(figsize=(12, 7))
        colors = pf.theme_colors()
        n = len(order)
        for i, label in enumerate(order):
            level = (n - 1 - i) * spread  # first listed (Duarte) highest
            c = colors[i % len(colors)]
            ax.plot(cw_data["mw_frequencies"], _norm(cw_data["spectra"][label]) + level,
                    color=c, lw=2, ls="--", label=f"{label} CW")
            if label in pulsed_data["spectra"]:
                ax.plot(pulsed_data["mw_frequencies"], _norm(pulsed_data["spectra"][label]) + level,
                        color=c, lw=2, ls="-", label=f"{label} pulsed")
        for res in (P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field):
            ax.axvline(res, ls="dotted", color="grey", lw=1.2)
        ax.set_xlabel("Frequency (MHz)", fontsize=18)
        ax.set_ylabel("PL (a.u.)", fontsize=18)
        ax.set_title(f"ODMR: CW (dashed) vs pulsed (solid), B={field:.0f} G "
                     f"(displaced {spread:g}/model)", fontsize=14)
        pf.place_legend(ax, fontsize=10)
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_odmr_snr_window_result(data: dict, window_us: float,
                                save_as: str | None = "odmr_snr_window.png"):
    """Compare an ODMR spectrum integrated over the **full** readout vs over an **SNR-optimal**
    window (``window_us``, e.g. ``compute_snr()["optimum"]["readtime"]``), per model. The dynamics
    are identical — only the integration window of the readout PL differs — so this shows how the
    optimal readout time reshapes the dip contrast. ``data`` from
    ``compute_odmr(..., return_readout_trace=True)``."""
    freqs = np.asarray(data["mw_frequencies"], dtype=float)
    field = data["field"]
    mode = "pulsed" if data["pulsed"] else "CW"
    t_full = data["t_readout"]

    def spectrum(label, w):
        tr = data["readout_traces"][label]
        tt = data["readout_times"][label]
        return max_reg(np.array([integrate_readout(tr[i], tt[i], w) for i in range(len(tr))]))

    def build():
        models = list(data["readout_traces"])
        n = len(models)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), squeeze=False)
        for ax, label in zip(axes[0], models):
            ax.plot(freqs, spectrum(label, None), lw=2, ls="--",
                    color=pf.theme_tune("chocolate"), label=f"full ({t_full:.1f} $\\mu$s)")
            ax.plot(freqs, spectrum(label, window_us), lw=2,
                    color=pf.theme_tune("dodgerblue"), label=f"window ({window_us:.2f} $\\mu$s)")
            for res in (P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field):
                ax.axvline(res, ls="dotted", color="grey", lw=1.0)
            ax.set_xlabel("Frequency (MHz)", fontsize=14)
            ax.set_ylabel("PL (a.u.)", fontsize=14)
            ax.set_title(label, fontsize=13)
            ax.minorticks_on()
            pf.place_legend(ax, fontsize=10)
        fig.suptitle(f"{mode} ODMR: full vs SNR-optimal readout window, B={field:.0f} G",
                     fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_ramsey_result(data: dict, save_as: str | None = "ramsey.png"):
    fits: dict = {}

    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        for label, entry in data["signals"].items():
            _, fit = pf.plot_ramsey(data["free_times"], entry["signal"], data["field"],
                                    data["rabi"], ax=ax, label=label,
                                    has_hyperfine=entry["has_hyperfine"])
            fits[label] = fit
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, fits


def _hyperfine_apar(model_label: str) -> float:
    """Parallel hyperfine coupling A_parallel (MHz) for a model — the expected Ramsey fringe at
    B=0. Duarte uses the anisotropic tensor (`A_PAR`), Doherty/others the isotropic `A_GS`."""
    return A_PAR[0] if model_label == "Duarte" else A_GS[0]


def _ramsey_fit_candidates(t, y, has_hf: bool, field: float, apar: float):
    """Build the (name, func, param_names, guess) candidate list for a Ramsey fringe, seeding the
    fringe frequency from the FFT peak and falling back to the hyperfine splitting ``2*pi*apar``
    (HF) or the Zeeman drive ``2*pi*MU_E*B`` (B!=0) — never 0 — and ``tau`` from the envelope or
    ``T2_GS``."""
    amp = (np.max(y) - np.min(y)) / 2 or 1.0
    off = (np.max(y) + np.min(y)) / 2
    fft_om = _fringe_frequency_guess(t, y)
    if fft_om and fft_om > 0:
        om0 = fft_om
    elif has_hf:
        om0 = 2 * np.pi * apar
    elif field != 0:
        om0 = 2 * np.pi * P.MU_E * field
    else:
        om0 = 2 * np.pi * apar  # last resort, never 0
    tau0 = _decay_time_guess(t, y) or T2_GS
    return [
        ("damp_cos", damp_cos, ["A", "om", "phi", "tau", "D"], [amp, om0, np.pi / 2, tau0, off]),
        ("damp_sin", damp_sin, ["A", "om", "phi", "tau", "D"], [amp, om0, 0.0, tau0, off]),
        ("beat2", beat2, ["A", "om1", "om2", "tau", "D"], [amp, om0, om0 / 3, tau0, off]),
        ("expo", expo, ["A", "tau", "D"], [amp, tau0, off]),
        ("stretched_exp", stretched_exp, ["A", "tau", "beta", "D"], [amp, tau0, 1.0, off]),
    ]


def _taylor_panel(ax, t, y, degree: int, xlabel: str = r"$\tau\ (\mu s)$"):
    """Plot the data + a least-squares polynomial (truncated Taylor series) of order ``degree`` on
    ``ax`` and title it with the polynomial's R^2. Reused by the Ramsey/echo best-fit figures as the
    third panel (a power-series approximation, contrasting the physical best-fit models)."""
    x_dense = np.linspace(t.min(), t.max(), 1000)
    _, poly = taylor_fit(t, y, degree)
    resid = y - poly(t)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) or float("nan")
    r2 = float(1.0 - np.sum(resid**2) / ss_tot)
    ax.plot(t, y, "o", ms=4, alpha=0.6, color=pf.theme_tune("dodgerblue"))
    ax.plot(x_dense, poly(x_dense), lw=3, color=pf.theme_tune("forestgreen"))
    ax.set_title(f"Taylor (poly deg {degree})\n$R^2$={r2:.4f}", fontsize=14)
    ax.set_xlabel(xlabel, fontsize=14)
    span = (float(y.max()) - float(y.min())) or 1.0  # clip polynomial blow-up to the data range
    ax.set_ylim(y.min() - 0.25 * span, y.max() + 0.25 * span)
    ax.minorticks_on()
    return r2


def plot_ramsey_best_fits_result(data: dict, model_label: str, top_n: int = 2,
                                 taylor_degree: int = 8,
                                 save_as: str | None = "ramsey_best_fits.png"):
    """Fit several candidate models to one model's Ramsey fringe and show the ``top_n`` best
    (lowest reduced chi-square) side by side, plus a final panel with a polynomial (truncated Taylor
    series) least-squares fit. Returns ``(fig, ranked)`` where ``ranked`` is the full
    :func:`pf.best_fit` ranking (best first), so the caller can render :func:`show_ramsey_fit_table`.
    Guesses are seeded from the expected simulation values (hyperfine ``A_parallel``, ``T2_GS``,
    B/Rabi) and the signal FFT."""
    entry = data["signals"][model_label]
    field, rabi = data["field"], data["rabi"]
    drive = data.get("drive", P.D_GS - P.MU_E * field)
    t = np.asarray(data["free_times"], dtype=float)
    y = stand(np.real(np.asarray(entry["signal"])))
    apar = _hyperfine_apar(model_label)
    candidates = _ramsey_fit_candidates(t, y, entry["has_hyperfine"], field, apar)
    ranked = pf.best_fit(t, y, candidates)
    shown = ranked[:top_n]

    def build():
        n = len(shown) + 1  # best fits + Taylor panel
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
        x_dense = np.linspace(t.min(), t.max(), 1000)
        for ax, r in zip(axes[0], shown):
            ax.plot(t, y, "o", ms=4, alpha=0.6, color=pf.theme_tune("dodgerblue"))
            ax.plot(x_dense, r["func"](x_dense, *r["popt"]), lw=3,
                    color=pf.theme_tune("chocolate"))
            ax.set_title(f"{r['name']}\n$R^2$={r['r2']:.4f}", fontsize=14)
            ax.set_xlabel(r"$\tau\ (\mu s)$", fontsize=14)
            ax.minorticks_on()
        _taylor_panel(axes[0, -1], t, y, taylor_degree)
        if not shown:
            axes[0, 0].text(0.5, 0.95, "no physical fit converged", ha="center", va="top",
                            transform=axes[0, 0].transAxes)
        axes[0, 0].set_ylabel("contrast (a.u.)", fontsize=14)
        fig.suptitle(f"Ramsey best fits — {model_label} (B={field:.0f} G, "
                     rf"$\Omega_r$={rabi:.2f} MHz, drive={drive:.1f} MHz)", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, ranked


def _fringe_mhz(t, y):
    """Dominant fringe frequency in MHz (FFT peak) of a standardized signal, or ``nan``."""
    om = _fringe_frequency_guess(np.asarray(t, dtype=float), y)
    return float(om / (2 * np.pi)) if om else float("nan")


def plot_ramsey_field_comparison_result(zero_data: dict, field_data: dict, model_label: str,
                                        save_as: str | None = "ramsey_field_comparison.png"):
    """Compare the zero-field and finite-field Ramsey fringe for one model to separate the hyperfine
    splitting (the B=0 fringe) from any field-dependent (Zeeman) shift. Left panel overlays the two
    standardized signals vs ``tau``; right panel overlays their FFTs. Returns ``(fig, summary)`` with
    the FFT-peak fringe of each (``f_zero``/``f_field`` in MHz), their difference ``delta_f`` and the
    field inferred from it (``B_inferred = delta_f / MU_E``) next to the actual ``field``.

    Note: if the simulation retracks the drive to resonance per field, the fringe stays ~hyperfine
    and ``delta_f ~ 0`` — i.e. B is not recoverable from the on-resonance fringe; the figure makes
    that explicit rather than asserting a value."""
    t0 = np.asarray(zero_data["free_times"], dtype=float)
    y0 = stand(np.real(np.asarray(zero_data["signals"][model_label]["signal"])))
    tf = np.asarray(field_data["free_times"], dtype=float)
    yf = stand(np.real(np.asarray(field_data["signals"][model_label]["signal"])))
    field = field_data["field"]
    drive = field_data.get("drive", P.D_GS - P.MU_E * field)
    f_zero, f_field = _fringe_mhz(t0, y0), _fringe_mhz(tf, yf)
    delta_f = f_field - f_zero
    diff = spectrum_difference(t0, y0, yf)
    f_peak = diff["f_peakdiff"] if diff else float("nan")
    summary = {"f_zero": f_zero, "f_field": f_field, "delta_f": delta_f,
               "B_inferred": delta_f / P.MU_E, "field": float(field), "model": model_label,
               "f_peakdiff": f_peak, "area_diff": diff["area_diff"] if diff else float("nan"),
               "B_from_peakdiff": f_peak / P.MU_E if np.isfinite(f_peak) else float("nan")}

    def build():
        fig, axes = plt.subplots(1, 3, figsize=(19, 6))
        axes[0].plot(t0, y0, lw=2.5, color=pf.theme_tune("dodgerblue"), label="B = 0 G")
        axes[0].plot(tf, yf, lw=2.5, color=pf.theme_tune("chocolate"), label=f"B = {field:.0f} G")
        axes[0].set_xlabel(r"$\tau\ (\mu s)$", fontsize=15)
        axes[0].set_ylabel("contrast (a.u.)", fontsize=15)
        axes[0].set_title("Ramsey signal: 0 vs B", fontsize=14)
        axes[0].minorticks_on()
        pf.place_legend(axes[0], fontsize=11)
        pf.plot_fft(t0, y0, ax=axes[1], label="B=0", lw=2, fontsize=15)
        pf.plot_fft(tf, yf, ax=axes[1], label=f"B={field:.0f}G", lw=2, fontsize=15)
        axes[1].set_title(f"FFT: f0={f_zero:.3g}, fB={f_field:.3g} MHz\n"
                          rf"$\Delta f$={delta_f:.3g} MHz $\to$ B={summary['B_inferred']:.3g} G "
                          f"(actual {field:.0f} G)", fontsize=13)
        if diff is not None:
            axes[2].plot(diff["f"], diff["d_re"], lw=1.8, color=pf.theme_tune("dodgerblue"),
                         label=r"$\Delta$Re")
            axes[2].plot(diff["f"], diff["d_im"], lw=1.8, ls="--",
                         color=pf.theme_tune("chocolate"), label=r"$\Delta$Im")
            axes[2].plot(diff["f"], diff["d_complex_abs"], lw=2.2,
                         color=pf.theme_tune("forestgreen"), label=r"$|F_B-F_0|$")
            axes[2].set_xlim(-5, 5)
            axes[2].set_title(rf"spectrum diff: $\int|\Delta F|$={summary['area_diff']:.3g}, "
                              rf"$f_{{\rm peak}}$={summary['f_peakdiff']:.3g} MHz", fontsize=13)
            pf.place_legend(axes[2], fontsize=11)
        axes[2].set_xlabel("Frequency (MHz)", fontsize=15)
        axes[2].minorticks_on()
        fig.suptitle(f"Ramsey 0-vs-field comparison — {model_label} "
                     f"(drive={drive:.1f} MHz)", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary


def _ramsey_fringe_fit_mhz(t, y, has_hf, field, apar):
    """Fringe frequency (MHz) from the best oscillatory candidate's ``om``/``om1`` (``nan`` if the
    winning fits carry no oscillation, e.g. a pure decay)."""
    ranked = pf.best_fit(t, y, _ramsey_fit_candidates(t, y, has_hf, field, apar))
    for r in ranked:
        for key in ("om", "om1"):
            if key in r["params"]:
                return abs(r["params"][key][0]) / (2 * np.pi)
    return float("nan")


def plot_ramsey_field_sweep_result(zero_data: dict, field_datas: dict, model_label: str,
                                   save_as: str | None = "ramsey_field_sweep.png"):
    """Recover the applied B from the Ramsey fringe across many fields, two ways. Top row: temporal
    fringes, FFTs, and fringe-frequency-vs-B (the fringe ∝ ``μₑB`` with an a-priori unknown constant,
    so the **slope** measures it — ``slope/μₑ`` — and ``B=(f-f0)/slope`` follows; the fringe is read
    both from the FFT peak and the best fit). Bottom row: the **full complex spectrum difference**
    vs the 0-field (``ΔRe``/``ΔIm`` and ``|F(B)-F(0)|`` with its peaks marked) plus two further B
    estimates: from the **Δ-peak frequency** vs B (the side-lobe structure single-peak subtraction
    misses) and from the integrated change ``∫|ΔF|df`` vs B.

    Returns ``(fig, summary)`` with ``slope``/``slope_over_mu_e``/``f0``, ``slope_peak``/``fpeak0``,
    ``slope_area``/``area0``, and a ``per_field`` list (``field``, ``f_fft``, ``f_fit``, ``f_peakdiff``,
    ``area_diff``, ``B_from_slope``, ``B_from_peakfreq``, ``B_from_diff``, ``B_expected``)."""
    has_hf = bool(zero_data["signals"][model_label]["has_hyperfine"])
    apar = _hyperfine_apar(model_label)

    def prep(d):
        t = np.asarray(d["free_times"], dtype=float)
        y = stand(np.real(np.asarray(d["signals"][model_label]["signal"])))
        return t, y

    t0, y0 = prep(zero_data)
    sig_list = [(0.0, t0, y0)]
    for field, d in sorted(field_datas.items()):
        sig_list.append((float(field), *prep(d)))

    pts, diffs = [], []
    for field, t, y in sig_list:
        diff = spectrum_difference(t0, y0, y)
        diffs.append((field, diff))
        pts.append((field, _fringe_mhz(t, y), _ramsey_fringe_fit_mhz(t, y, has_hf, field, apar),
                    diff["f_peakdiff"] if diff else float("nan"),
                    diff["area_diff"] if diff else float("nan")))

    bs = np.array([p[0] for p in pts])
    fs = np.array([p[2] if np.isfinite(p[2]) else p[1] for p in pts])
    fpeaks = np.array([p[3] for p in pts])
    areas = np.array([p[4] for p in pts])

    def _lin(x, yv):  # linear fit over the finite points; (nan, nan) if too few
        m = np.isfinite(yv)
        if m.sum() < 2:
            return float("nan"), float("nan")
        sl, ic = np.polyfit(x[m], yv[m], 1)
        return float(sl), float(ic)

    slope, f0 = _lin(bs, fs)
    slope_peak, fpeak0 = _lin(bs, fpeaks)
    slope_area, area0 = _lin(bs, areas)
    good_slope = np.isfinite(slope) and slope != 0
    good_peak = np.isfinite(slope_peak) and slope_peak != 0
    good_area = np.isfinite(slope_area) and slope_area != 0

    per_field = []
    for field, f_fft, f_fit, f_peak, area in pts:
        f_use = f_fit if np.isfinite(f_fit) else f_fft
        per_field.append({
            "field": field, "f_fft": f_fft, "f_fit": f_fit, "f_peakdiff": f_peak,
            "area_diff": area, "B_expected": field,
            "B_from_slope": (f_use - f0) / slope if good_slope else float("nan"),
            "B_from_peakfreq": (f_peak - fpeak0) / slope_peak if good_peak else float("nan"),
            "B_from_diff": (area - area0) / slope_area if good_area else float("nan")})
    summary = {"slope": float(slope), "f0": float(f0), "model": model_label,
               "slope_over_mu_e": float(slope / P.MU_E) if good_slope else float("nan"),
               "slope_peak": slope_peak, "fpeak0": fpeak0,
               "slope_area": slope_area, "area0": area0, "per_field": per_field}

    def build():
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for field, t, y in sig_list:
            axes[0, 0].plot(t, y, lw=2, label=f"{field:.0f} G")
        axes[0, 0].set_xlabel(r"$\tau\ (\mu s)$", fontsize=13)
        axes[0, 0].set_ylabel("contrast (a.u.)", fontsize=13)
        axes[0, 0].set_title("Ramsey fringes", fontsize=13)
        axes[0, 0].minorticks_on()
        pf.place_legend(axes[0, 0], fontsize=9)
        for field, t, y in sig_list:
            pf.plot_fft(t, y, ax=axes[0, 1], label=f"{field:.0f}G", lw=2, fontsize=13)
        axes[0, 1].set_title("FFTs", fontsize=13)
        axes[0, 2].plot(bs, fs, "o", ms=8, color=pf.theme_tune("dodgerblue"))
        if good_slope:
            xx = np.linspace(bs.min(), bs.max(), 50)
            axes[0, 2].plot(xx, slope * xx + f0, lw=2.5, color=pf.theme_tune("chocolate"),
                            label=f"slope={slope:.3g} MHz/G\n"
                                  rf"slope/$\mu_e$={slope / P.MU_E:.3g}")
            pf.place_legend(axes[0, 2], fontsize=9)
        axes[0, 2].set_xlabel("B (G)", fontsize=13)
        axes[0, 2].set_ylabel("fringe (MHz)", fontsize=13)
        axes[0, 2].set_title("fringe vs B (linear fit)", fontsize=13)
        axes[0, 2].minorticks_on()
        for field, diff in diffs:
            if diff is None or field == 0.0:
                continue
            axes[1, 0].plot(diff["f"], diff["d_re"], lw=1.8, label=rf"$\Delta$Re {field:.0f}G")
            axes[1, 0].plot(diff["f"], diff["d_im"], lw=1.2, ls="--",
                            label=rf"$\Delta$Im {field:.0f}G")
            line, = axes[1, 1].plot(diff["f"], diff["d_complex_abs"], lw=1.8, label=f"{field:.0f}G")
            pks_f, pks_h = diff.get("peaks_f"), diff.get("peaks_h")
            if pks_f is not None and len(pks_f):  # mark the detected Δ peaks used for B-from-peak
                axes[1, 1].plot(pks_f[:3], pks_h[:3], "v", ms=7, color=line.get_color())
        for ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlim(-5, 5)
            ax.set_xlabel("Frequency (MHz)", fontsize=13)
            ax.minorticks_on()
        axes[1, 0].set_title(r"$\Delta$Re / $\Delta$Im vs 0-field", fontsize=13)
        axes[1, 1].set_title(r"$|F(B)-F(0)|$ ($\blacktriangledown$ peaks)", fontsize=13)
        pf.place_legend(axes[1, 0], fontsize=8)
        pf.place_legend(axes[1, 1], fontsize=8)
        # B inference from the Δ-peak frequency (left axis) and the integrated change (right axis)
        ax_pk = axes[1, 2]
        ax_pk.plot(bs, fpeaks, "o", ms=8, color=pf.theme_tune("mediumpurple"))
        if good_peak:
            xx = np.linspace(bs.min(), bs.max(), 50)
            ax_pk.plot(xx, slope_peak * xx + fpeak0, lw=2.5, color=pf.theme_tune("mediumpurple"),
                       label=f"Δ-peak slope={slope_peak:.3g} MHz/G")
            pf.place_legend(ax_pk, fontsize=8)
        ax_pk.set_xlabel("B (G)", fontsize=13)
        ax_pk.set_ylabel("Δ-peak freq (MHz)", color=pf.theme_tune("mediumpurple"), fontsize=12)
        ax_pk.set_title("field from Δ-spectrum", fontsize=13)
        ax_pk.minorticks_on()
        ax_area = ax_pk.twinx()
        ax_area.plot(bs, areas, "s", ms=7, color=pf.theme_tune("forestgreen"))
        if good_area:
            xx = np.linspace(bs.min(), bs.max(), 50)
            ax_area.plot(xx, slope_area * xx + area0, lw=2.0, ls="--",
                         color=pf.theme_tune("forestgreen"))
        ax_area.set_ylabel(r"$\int|\Delta F|\,df$", color=pf.theme_tune("forestgreen"), fontsize=12)
        fig.suptitle(f"Ramsey field sweep — {model_label}", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary


_PL_VS_B_LINESTYLES = ["-", "--", "-.", ":"]


def plot_pl_vs_b_result(data: dict, save_as: str | None = "pl_vs_b.png"):
    """PL vs B for every (model, orientation-angle) curve, with a coherent dissertation scheme:
    color per angle (shared across models), linestyle per model. All curves go through a single
    :func:`pf.plot_pl_vs_b` call so the styling and the outside legend stay consistent."""
    curves, labels, colors, linestyles, alphas = [], [], [], [], []
    for m_idx, (label, per_angle) in enumerate(data["curves"].items()):
        ls = _PL_VS_B_LINESTYLES[m_idx % len(_PL_VS_B_LINESTYLES)]
        for a_idx, (angle_key, pl) in enumerate(per_angle.items()):
            curves.append(pl)
            labels.append(f"{label} {angle_key}")
            colors.append(_LEVEL_PALETTE[a_idx % len(_LEVEL_PALETTE)])
            linestyles.append(ls)
            # solid (no-HF) curves get some transparency so a dashed curve sitting on top of an
            # identical solid one stays visible; dashed/other styles stay opaque.
            alphas.append(0.6 if ls == "-" else 1.0)

    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        pf.plot_pl_vs_b(data["fields"], curves, labels=labels, ax=ax,
                        colors=colors, linestyles=linestyles, alphas=alphas)
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_snr_result(data: dict, save_as: str | None = "snr.png"):
    """Final 1-D SNR sweeps (each parameter swept with the others at the optimum) plus a
    convergence panel tracking the optimized SNR per iteration of the iterative optimizer."""
    history = data.get("history", [])

    def build():
        fig, axes = plt.subplots(3, 2, figsize=(13, 13))
        pf.plot_snr(data["readtimes"], data["snr_readtime"], "readout time ($\\mu$s)", ax=axes[0, 0])
        pf.plot_snr(data["readout_pumps"], data["snr_readout"], "readout pump (MHz)", ax=axes[0, 1])
        pf.plot_snr(data["rabis"], data["snr_rabi"], "$\\Omega_r$ (MHz)", ax=axes[1, 0])
        pf.plot_snr(data["init_pumps"], data["snr_init"], "init pump (MHz)", ax=axes[1, 1])
        conv = axes[2, 0]
        if history:
            conv.plot(range(1, len(history) + 1), [h["_value"] for h in history],
                      "-o", lw=3, color=pf.theme_tune("forestgreen"))
        conv.set_xlabel("iteration", fontsize=18)
        conv.set_ylabel("optimized SNR", fontsize=18)
        status = "converged" if data.get("converged") else "max-iters"
        conv.set_title(f"Convergence ({data.get('method', 'coordinate')}, {status})", fontsize=14)
        conv.minorticks_on()
        axes[2, 1].axis("off")
        opt = data.get("optimum", {})
        axes[2, 1].text(0.0, 0.95, "Optimum:", fontsize=15, va="top",
                        transform=axes[2, 1].transAxes)
        for i, (k, v) in enumerate(opt.items()):
            axes[2, 1].text(0.05, 0.80 - 0.12 * i, f"{k} = {v:.3g}", fontsize=13, va="top",
                            transform=axes[2, 1].transAxes)
        fig.tight_layout()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_benchmark_result(data: dict, save_as: str | None = "benchmark.png"):
    labels = data["labels"]
    r = data["results"]

    def build():
        fig, ax = plt.subplots(figsize=(9, 6))
        pf.plot_benchmark(
            labels,
            [r[m]["seq_mean"] for m in labels], [r[m]["seq_std"] for m in labels],
            [r[m]["par_mean"] for m in labels], [r[m]["par_std"] for m in labels], ax=ax)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def _spin_echo_candidates(t, y):
    """(name, func, param_names, guess) candidates for an echo decay: pure/stretched exponential
    plus damped oscillations (the echo can show small fringes). Seeds ``tau`` from ``T2_GS`` and any
    oscillation from the FFT peak (fallback ~1 MHz)."""
    amp = (np.max(y) - np.min(y)) / 2 or 1.0
    off = (np.max(y) + np.min(y)) / 2
    om0 = _fringe_frequency_guess(t, y) or (2 * np.pi)
    return [
        ("expo", expo, ["A", "tau", "D"], [amp, T2_GS, off]),
        ("stretched_exp", stretched_exp, ["A", "tau", "beta", "D"], [amp, T2_GS, 1.0, off]),
        ("damp_cos", damp_cos, ["A", "om", "phi", "tau", "D"], [amp, om0, np.pi / 2, T2_GS, off]),
        ("damp_sin", damp_sin, ["A", "om", "phi", "tau", "D"], [amp, om0, 0.0, T2_GS, off]),
    ]


def plot_spin_echo_result(data: dict, fit: bool = True, save_as: str | None = "spin_echo.png"):
    """Hahn-echo decay vs total echo time per model. With ``fit=True`` a best-of-many fit is run per
    curve (expo / stretched-exp / damped cos / damped sin) and the lowest reduced-chi-square model is
    overlaid. The returned ``fits`` dict is ``{label: {"model", "r2", "params"}}`` — reported for
    information only (echo physics interpretation pending). With ``fit=False`` the raw curves are
    plotted and only ``fig`` is returned."""
    fits: dict = {}
    t = np.asarray(data["echo_times"], dtype=float)
    best_per_label: dict = {}
    if fit:
        for label, signal in data["signals"].items():
            y = np.real(np.asarray(signal))
            ranked = pf.best_fit(t, y, _spin_echo_candidates(t, y))
            if ranked:
                best_per_label[label] = ranked[0]
                fits[label] = {"model": ranked[0]["name"], "r2": ranked[0]["r2"],
                               "params": ranked[0]["params"]}

    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        x_dense = np.linspace(t.min(), t.max(), 1000)
        for label, signal in data["signals"].items():
            y = np.real(np.asarray(signal))
            line, = ax.plot(t, y, "o", ms=4, alpha=0.6, label=label)
            best = best_per_label.get(label)
            if best is not None:
                ax.plot(x_dense, best["func"](x_dense, *best["popt"]), lw=3, color=line.get_color(),
                        label=f"{label} fit: {best['name']} ($R^2$={best['r2']:.3f})")
        drive = data.get("drive", P.D_GS - P.MU_E * data["field"])
        ax.set_xlabel(r"echo time $2\tau$ ($\mu$s)", fontsize=18)
        ax.set_ylabel("PL (a.u.)", fontsize=18)
        ax.set_title(f"Spin echo (B={data['field']:.0f} G, drive={drive:.1f} MHz)", fontsize=18)
        pf.place_legend(ax, fontsize=12)
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return (fig, fits) if fit else fig


def plot_spin_echo_best_fits_result(data: dict, model_label: str, top_n: int = 2,
                                    taylor_degree: int = 8,
                                    save_as: str | None = "spin_echo_best_fits.png"):
    """Spin-echo analogue of :func:`plot_ramsey_best_fits_result`: fit the echo decay for one model
    with the echo candidate set (expo / stretched-exp / damped cos / damped sin), show the ``top_n``
    best (lowest reduced chi-square) side by side, plus a final polynomial (truncated Taylor series)
    panel. Returns ``(fig, ranked)``."""
    field = data["field"]
    drive = data.get("drive", P.D_GS - P.MU_E * field)
    t = np.asarray(data["echo_times"], dtype=float)
    y = np.real(np.asarray(data["signals"][model_label]))
    ranked = pf.best_fit(t, y, _spin_echo_candidates(t, y))
    shown = ranked[:top_n]
    xlabel = r"echo time $2\tau$ ($\mu$s)"

    def build():
        n = len(shown) + 1  # best fits + Taylor panel
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
        x_dense = np.linspace(t.min(), t.max(), 1000)
        for ax, r in zip(axes[0], shown):
            ax.plot(t, y, "o", ms=4, alpha=0.6, color=pf.theme_tune("dodgerblue"))
            ax.plot(x_dense, r["func"](x_dense, *r["popt"]), lw=3, color=pf.theme_tune("chocolate"))
            ax.set_title(f"{r['name']}\n$R^2$={r['r2']:.4f}", fontsize=14)
            ax.set_xlabel(xlabel, fontsize=14)
            ax.minorticks_on()
        _taylor_panel(axes[0, -1], t, y, taylor_degree, xlabel=xlabel)
        if not shown:
            axes[0, 0].text(0.5, 0.95, "no physical fit converged", ha="center", va="top",
                            transform=axes[0, 0].transAxes)
        axes[0, 0].set_ylabel("contrast (a.u.)", fontsize=14)
        fig.suptitle(f"Spin echo best fits — {model_label} (B={field:.0f} G, "
                     f"drive={drive:.1f} MHz)", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, ranked


def plot_spin_echo_field_sweep_result(zero_data: dict, field_datas: dict, model_label: str,
                                      save_as: str | None = "spin_echo_field_sweep.png"):
    """Spin-echo analogue of :func:`plot_ramsey_field_sweep_result`. T2 (the decay ``tau``) is the
    echo observable and needs no 0-field comparison; any residual oscillation fringe is compared to
    the 0-field reference via a fringe-vs-B linear fit (echo refocuses static dephasing, so the
    fringe — and the slope — are expected to be ~0). Returns ``(fig, summary)`` with ``slope``,
    ``slope_over_mu_e``, ``f0`` and a ``per_field`` list (``field``, ``tau``, ``f_fft``, ``f_fit``,
    ``B_from_slope``, ``B_expected``)."""
    def prep(d):
        t = np.asarray(d["echo_times"], dtype=float)
        y = np.real(np.asarray(d["signals"][model_label]))
        return t, y

    t0, y0 = prep(zero_data)
    sig_list = [(0.0, t0, y0)]
    for field, d in sorted(field_datas.items()):
        sig_list.append((float(field), *prep(d)))

    pts = []
    for field, t, y in sig_list:
        ranked = pf.best_fit(t, y, _spin_echo_candidates(t, y))
        best = ranked[0] if ranked else None
        tau = best["params"].get("tau", (float("nan"),))[0] if best else float("nan")
        f_fit = float("nan")
        if best:
            for k in ("om", "om1"):
                if k in best["params"]:
                    f_fit = abs(best["params"][k][0]) / (2 * np.pi)
                    break
        diff = spectrum_difference(t0, y0, y)
        pts.append((field, tau, _fringe_mhz(t, y), f_fit,
                    diff["f_peakdiff"] if diff else float("nan"),
                    diff["area_diff"] if diff else float("nan")))

    bs = np.array([p[0] for p in pts])
    fs = np.array([p[3] if np.isfinite(p[3]) else p[2] for p in pts])
    mask = np.isfinite(fs)
    slope, f0 = (np.polyfit(bs[mask], fs[mask], 1) if mask.sum() >= 2
                 else (float("nan"), float("nan")))
    good_slope = np.isfinite(slope) and slope != 0
    per_field = []
    for field, tau, f_fft, f_fit, f_peak, area in pts:
        f_use = f_fit if np.isfinite(f_fit) else f_fft
        b_slope = (f_use - f0) / slope if good_slope else float("nan")
        per_field.append({"field": field, "tau": tau, "f_fft": f_fft, "f_fit": f_fit,
                          "f_peakdiff": f_peak, "area_diff": area,
                          "B_from_slope": b_slope, "B_expected": field})
    summary = {"slope": float(slope), "f0": float(f0), "model": model_label,
               "slope_over_mu_e": float(slope / P.MU_E) if good_slope else float("nan"),
               "per_field": per_field}

    def build():
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for field, t, y in sig_list:
            axes[0].plot(t, y, lw=2, label=f"{field:.0f} G")
        axes[0].set_xlabel(r"echo time $2\tau$ ($\mu$s)", fontsize=14)
        axes[0].set_ylabel("contrast (a.u.)", fontsize=14)
        axes[0].set_title("Echo decays", fontsize=14)
        axes[0].minorticks_on()
        pf.place_legend(axes[0], fontsize=9)
        for field, t, y in sig_list:
            pf.plot_fft(t, y, ax=axes[1], label=f"{field:.0f}G", lw=2, fontsize=14)
        axes[1].set_title("FFTs", fontsize=14)
        axes[2].plot(bs, fs, "o", ms=8, color=pf.theme_tune("dodgerblue"))
        if good_slope:
            xx = np.linspace(bs.min(), bs.max(), 50)
            axes[2].plot(xx, slope * xx + f0, lw=2.5, color=pf.theme_tune("chocolate"),
                         label=f"slope={slope:.3g} MHz/G")
            pf.place_legend(axes[2], fontsize=10)
        axes[2].set_xlabel("B (G)", fontsize=14)
        axes[2].set_ylabel("fringe (MHz)", fontsize=14)
        axes[2].set_title("fringe vs B (linear fit)", fontsize=14)
        axes[2].minorticks_on()
        fig.suptitle(f"Spin echo field sweep — {model_label}", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary

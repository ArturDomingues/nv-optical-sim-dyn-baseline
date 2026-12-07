"""Plot wrappers: build a figure, dual-theme save, return the dark figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import core.plot_funcs as pf
from core import protocols as P
from core.constants import A_GS, D_ES, T2_GS
from core.plot_funcs.spectra import (
    _decay_time_guess,
    _fringe_frequency_guess,
    spectrum_difference,
)
from core.protocols.analysis import expected_fringes, field_from_fringe
from core.utils import (
    echo_decay,
    eseem_echo,
    expo,
    gen_gauss,
    lorent,
    max_reg,
    ramsey_decay,
    stand,
    stretched_exp,
    taylor_fit,
    two_cos_decay,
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

def plot_odmr_2pi_comparison_result(data: dict,
                                    save_as: str | None = "odmr_2pi_full_b100.png",
                                    zoom_peak: str | float = "lower",
                                    zoom_halfwidth: float | None = None):
    """Current-convention vs 2pi-fixed ODMR spectra, full range + hyperfine zoom.

    2x2 grid built from the same two data sets (CW, pulsed):

    * top row    -- full spectra (CW | pulsed), as before; the zoomed window is shaded;
    * bottom row -- zoom around one Zeeman resonance (CW | pulsed), where the N-15
      hyperfine doublet ``f0 +- A_GS_par/2`` should show up. Sample points are drawn
      as markers so you can see whether the MW scan step resolves the doublet.

    Dashed markers sit at the Zeeman resonances ``f± = D_GS ± MU_E*B`` and dotted ones
    at their hyperfine satellites ``f± ± A_GS_par/2``. All curves use the same
    normalization in the top and bottom rows (max |y| of the full spectrum), so the zoom
    is a true magnification of the top panel. The bottom row has its own y-range
    (autoscaled to the window); the top row shares y between CW and pulsed.

    Parameters
    ----------
    zoom_peak : ``"lower"`` (f-), ``"upper"`` (f+) or a frequency in MHz.
    zoom_halfwidth : half-width of the zoom window in MHz (default ``3 * A_GS[0]``).

    Returns ``(fig, summary)``; ``summary["minima"]`` maps each curve to the absolute MHz
    positions of its interior local minima, ``summary["minima_zoom"]`` restricts them to
    the zoom window, and ``summary["zoom"]`` records the window actually used.
    """
    freqs = np.asarray(data["mw_frequencies"], dtype=float)
    field = float(data["field"])
    half_split = A_GS[0] / 2
    res = [P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field]
    satellites = [r + s for r in res for s in (-half_split, half_split)]
    in_range = lambda x: freqs.min() <= x <= freqs.max()  # noqa: E731

    def norm(y):
        y = np.asarray(y, dtype=float)
        m = np.max(np.abs(y))
        return y / m if m > 0 else y

    curves = {name: norm(y) for name, y in data["curves"].items()}

    # ---- zoom window -------------------------------------------------------------
    if isinstance(zoom_peak, str):
        if zoom_peak not in ("lower", "upper"):
            raise ValueError("zoom_peak must be 'lower', 'upper' or a frequency in MHz")
        f0 = res[0] if zoom_peak == "lower" else res[1]
        f0_label = r"f_-" if zoom_peak == "lower" else r"f_+"
    else:
        f0, f0_label = float(zoom_peak), r"f_0"
    if not in_range(f0):
        raise ValueError(f"zoom centre {f0:.1f} MHz is outside the scan range "
                         f"[{freqs.min():.1f}, {freqs.max():.1f}] MHz")
    hw = float(zoom_halfwidth) if zoom_halfwidth is not None else 3.0 * A_GS[0]
    mask = (freqs >= f0 - hw) & (freqs <= f0 + hw)
    if mask.sum() < 8:
        warnings.warn(f"only {int(mask.sum())} scan points inside the zoom window "
                      f"(+-{hw:.1f} MHz); the scan step is probably too coarse to resolve "
                      f"the hyperfine doublet (splitting {A_GS[0]:.2f} MHz).")

    # ---- summary -----------------------------------------------------------------
    minima = {}
    for name, y in data["curves"].items():
        yn = np.asarray(y, dtype=float)
        idx = [i for i in range(1, len(yn) - 1) if yn[i] < yn[i - 1] and yn[i] < yn[i + 1]]
        minima[name] = [float(freqs[i]) for i in idx]
    summary = {"minima": minima,
               "minima_zoom": {k: [m for m in v if abs(m - f0) <= hw]
                               for k, v in minima.items()},
               "dips_expected": sorted(x for x in res + satellites if in_range(x)),
               "zoom": {"center": f0, "halfwidth": hw, "n_points": int(mask.sum())},
               "field": field, "rabi": data["rabi"]}

    def build():
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes[0, 1].sharey(axes[0, 0])                 # full spectra share y; zooms do not
        axes[0, 1].tick_params(labelleft=False)

        for col, proto in enumerate(("cw", "pulsed")):
            y_cur = curves[f"{proto}_current"]
            y_2pi = curves[f"{proto}_2pi"]
            for row in (0, 1):
                ax = axes[row, col]
                zoom = row == 1
                kw = dict(lw=1.8, marker="o", ms=3) if zoom else dict(lw=2)
                ax.plot(freqs, y_cur, color=pf.theme_tune("dodgerblue"),
                        label="current convention", **kw)
                ax.plot(freqs, y_2pi, ls="--", color=pf.theme_tune("chocolate"),
                        label=r"static $H \times 2\pi$ (what-if)", **kw)

                for x in res:
                    if in_range(x) and (not zoom or abs(x - f0) <= hw):
                        ax.axvline(x, ls="dashed", color="grey", lw=1.2, alpha=0.7)
                for x in satellites:
                    if in_range(x) and (not zoom or abs(x - f0) <= hw):
                        ax.axvline(x, ls="dotted", color="grey", lw=1.0)

                if not zoom:
                    ax.axvspan(f0 - hw, f0 + hw, color="grey", alpha=0.15, lw=0)
                    ax.set_title(f"{proto.upper()} ODMR", fontsize=14)
                    pf.place_legend(ax, fontsize=10)
                else:
                    ax.set_xlim(f0 - hw, f0 + hw)
                    yw = np.concatenate([y_cur[mask], y_2pi[mask]])
                    if yw.size:
                        lo, hi = float(yw.min()), float(yw.max())
                        pad = 0.08 * (hi - lo) if hi > lo else 0.02
                        ax.set_ylim(lo - pad, hi + 3 * pad)   # head-room for the label
                    ax.annotate("", xy=(f0 - half_split, 0.88), xytext=(f0 + half_split, 0.88),
                                xycoords=("data", "axes fraction"),
                                textcoords=("data", "axes fraction"),
                                arrowprops=dict(arrowstyle="<->", color="grey", lw=1.2))
                    ax.text(f0, 0.90, rf"$A_\parallel$ = {A_GS[0]:.2f} MHz",
                            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=11)
                    ax.set_title(rf"{proto.upper()} ODMR — zoom at ${f0_label}$ = {f0:.1f} MHz",
                                 fontsize=14)

                ax.set_xlabel("Frequency (MHz)", fontsize=14)
                ax.minorticks_on()
                if col == 0:
                    ax.set_ylabel("PL (normalized)", fontsize=14)

        fig.suptitle(rf"Units convention vs hyperfine visibility — Doherty, "
                     rf"B={field:.0f} G, $\Omega_r$={data['rabi']:.2f} rad/$\mu$s "
                     rf"(dashed: $f_\pm$; dotted: $f_\pm \pm A_\parallel/2$)", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        return fig

    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary
#def plot_odmr_2pi_comparison_result(data: dict,
#                                    save_as: str | None = "odmr_2pi_full_b100.png"):
#    """Current-convention vs 2pi-fixed full ODMR spectra (Tutorial 5 appendix).

#    Two panels (CW | pulsed), each overlaying the normalized spectra of the shipped units
#    convention and the what-if 2pi-scaled static Hamiltonian
#    (:func:`compute_odmr_2pi_comparison`) on the **true MHz axis**, like the section-1
#    spectra. Dashed markers sit at the Zeeman resonances ``f± = D_GS ± MU_E*B`` and dotted
#    ones at their N-15 hyperfine satellites ``f± ± A_GS_par/2``. Dip positions are
#    convention-immune; only the widths (and hence the doublet visibility) differ — see
#    the README section "Units convention".

#    Returns ``(fig, summary)``; ``summary["minima"]`` maps each curve to the absolute MHz
#    positions of its interior local minima, so doublet resolution is reported numerically
#    against ``summary["dips_expected"]``.
#    """
#    freqs = np.asarray(data["mw_frequencies"], dtype=float)
#    field = float(data["field"])
#    half_split = A_GS[0] / 2
#    res = [P.D_GS - P.MU_E * field, P.D_GS + P.MU_E * field]
#    satellites = [r + s for r in res for s in (-half_split, half_split)]
#    in_range = lambda x: freqs.min() <= x <= freqs.max()  # noqa: E731

#    def norm(y):
#        y = np.asarray(y, dtype=float)
#        m = np.max(np.abs(y))
#        return y / m if m > 0 else y

#    minima = {}
#    for name, y in data["curves"].items():
#        yn = np.asarray(y, dtype=float)
#        idx = [i for i in range(1, len(yn) - 1) if yn[i] < yn[i - 1] and yn[i] < yn[i + 1]]
#        minima[name] = [float(freqs[i]) for i in idx]
#    summary = {"minima": minima,
#               "dips_expected": sorted(x for x in res + satellites if in_range(x)),
#               "field": field, "rabi": data["rabi"]}

#    def build():
#        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
#        for ax, proto in zip(axes, ("cw", "pulsed")):
#            ax.plot(freqs, norm(data["curves"][f"{proto}_current"]), lw=2,
#                    color=pf.theme_tune("dodgerblue"), label="current convention")
#            ax.plot(freqs, norm(data["curves"][f"{proto}_2pi"]), lw=2, ls="--",
#                    color=pf.theme_tune("chocolate"), label=r"static $H \times 2\pi$ (what-if)")
#            for x in res:
#                if in_range(x):
#                    ax.axvline(x, ls="dashed", color="grey", lw=1.2, alpha=0.7)
#            for x in satellites:
#                if in_range(x):
#                    ax.axvline(x, ls="dotted", color="grey", lw=1.0)
#            ax.set_xlabel("Frequency (MHz)", fontsize=14)
#            ax.set_title(f"{proto.upper()} ODMR", fontsize=14)
#            ax.minorticks_on()
#            pf.place_legend(ax, fontsize=10)
#        axes[0].set_ylabel("PL (normalized)", fontsize=14)
#        fig.suptitle(rf"Units convention vs hyperfine visibility — Doherty, "
#                     rf"B={field:.0f} G, $\Omega_r$={data['rabi']:.2f} rad/$\mu$s "
#                     rf"(dashed: $f_\pm$; dotted: $f_\pm \pm A_\parallel/2$)", fontsize=14)
#        fig.tight_layout(rect=(0, 0, 1, 0.92))
#        return fig
#    fig = save_both_themes(build, save_as) if save_as else build()
#    return fig, summary


_2PI_STYLE = {"current": ("dodgerblue", "-", "current convention"),
              "2pi": ("chocolate", "--", r"static $H \times 2\pi$ (what-if)")}


def plot_benchmark_maps_result(data: dict, save_as: str | None = "benchmark_maps.png"):
    """Bar chart of the QuTiP map-backend timings (:func:`compute_benchmark_maps`): mean ±
    std per backend; unavailable backends (e.g. ``mpi_pmap`` without ``mpi4py``) are drawn
    as empty slots labeled with the reason."""
    names = data["maps"]

    def build():
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(names))
        for xi, name in zip(x, names):
            r = data["results"].get(name, {})
            if "mean" in r:
                ax.bar(xi, r["mean"], yerr=r["std"], width=0.6, capsize=5,
                       color=pf.theme_tune("dodgerblue"))
                ax.text(xi, r["mean"], f" {r['mean']:.2f}s", ha="center", va="bottom",
                        fontsize=10)
            else:
                ax.text(xi, 0, "unavailable", ha="center", va="bottom", rotation=90,
                        fontsize=10, color="grey")
        ax.set_xticks(x, names, fontsize=11)
        ax.set_ylabel(f"time for {data['runs']} sequences (s)", fontsize=14)
        ax.set_title(f"QuTiP map backends — {data['model']} model, "
                     f"{data['platform_system']}", fontsize=14)
        ax.minorticks_on()
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_populations_2pi_comparison_result(
        data: dict, save_as: str | None = "populations_2pi_doherty.png"):
    """Population dynamics, current vs 2pi convention (Doherty), 1x2 panels sharing y.

    Each panel shows the ground-triplet populations (``n1``/``n2``/``n3`` = m_s 0/-1/+1),
    the **excited-state sum** ``n4+n5+n6`` (the dissertation separates the ES levels in the
    main sections; the appendix only needs their total), the **metastable** singlet ``n7``,
    and the driven-transition **coherence** ``n_c = <|-1><0|>`` (the m_s=0 <-> -1
    off-diagonal element Magaletti plots — it grows while the MW builds the superposition
    and vanishes under dephasing). Curve numbering/colors and the segment shading
    (Laser ON / MS depl / MW ON) match the section plots (:func:`pf.plot_popul`).

    Panels: Doherty current | Doherty x2pi | (when the cache carries the ``nohf_*`` runs) the
    **no-HF null control** with both conventions overlaid (solid = current, dashed = x2pi) —
    without hyperfine and with the retracked drive the detuning is zero, so the two must
    coincide. The Laser/ISC segments are rate-driven and nearly identical everywhere; only
    the Doherty MW segment differs (the README section "Units convention").
    """
    t = np.asarray(data["times"], dtype=float)
    # same index -> color mapping as pf.plot_popul: n_i -> colors[i-1], n_c -> colors[-1]
    curves = [(0, r"$n_1$ ($m_s{=}0$)"), (1, r"$n_2$ ($m_s{=}{-}1$)"),
              (2, r"$n_3$ ($m_s{=}{+}1$)"), (6, r"$n_7$ (metastable)")]
    # segment shading, same scheme as pf.plot_popul (sequence: Laser, Free, MW, Laser)
    shade_cycle = [("Laser ON", "palegreen"), ("MS depl", "lightblue"), ("MW ON", "orchid")]
    has_nohf = "nohf_current" in data["populations"]

    def draw_curves(ax, colors, pops, ls="-", labeled=True):
        for k, lbl in curves:
            ax.plot(t, pops[k], lw=2, ls=ls, color=colors[k], label=lbl if labeled else None)
        ax.plot(t, pops[3] + pops[4] + pops[5], lw=2, ls=ls, color=colors[3],
                label=r"$n_4{+}n_5{+}n_6$ (ES sum)" if labeled else None)
        ax.plot(t, pops[7], lw=2, ls=ls, color=colors[-1],
                label=r"$n_c$ (0,-1 coherence)" if labeled else None)

    def draw_shading(ax, labeled=True):
        counts: dict[str, int] = {}
        for n, (t0, t1) in enumerate(zip(data["tis"], data["tfs"])):
            name, color = shade_cycle[n % 3]
            counts[name] = counts.get(name, 0) + 1
            ax.axvspan(t0, t1, color=color, alpha=0.5 ** counts[name],
                       label=f"{name} #{counts[name]}" if labeled else None)

    def build():
        colors = pf.theme_colors()
        n_panels = 3 if has_nohf else 2
        fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5.5), sharey=True)
        for ax, tag in zip(axes[:2], ("current", "2pi")):
            draw_curves(ax, colors, np.asarray(data["populations"][tag]))
            draw_shading(ax)
            ax.set_xlabel(r"t ($\mu$s)", fontsize=14)
            ax.set_title(f"Doherty — {_2PI_STYLE[tag][2]}", fontsize=13)
            ax.minorticks_on()
            pf.place_legend(ax, fontsize=8)
        if has_nohf:
            ax = axes[2]
            draw_curves(ax, colors, np.asarray(data["populations"]["nohf_current"]))
            draw_curves(ax, colors, np.asarray(data["populations"]["nohf_2pi"]),
                        ls="--", labeled=False)
            draw_shading(ax, labeled=False)
            ax.set_xlabel(r"t ($\mu$s)", fontsize=14)
            ax.set_title("no-HF null control\n(solid: current, dashed: ×2π — coincide)",
                         fontsize=12)
            ax.minorticks_on()
            pf.place_legend(ax, fontsize=8)
        axes[0].set_ylabel("population", fontsize=14)
        fig.suptitle(f"Populations — units convention comparison "
                     f"(B={data['field']:.0f} G)", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_pl_2pi_comparison_result(data: dict, save_as: str | None = "pl_2pi_doherty.png"):
    """Readout PL traces (bright m_s=0 / dark pi-pulsed) and contrast, current vs 2pi
    (Doherty). Left: the four readout traces; right: the (s0, s1) references and derived
    contrast per convention. Returns ``(fig, summary)`` with ``summary = data['contrast']``."""
    t = np.asarray(data["times"], dtype=float)

    def build():
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
        for tag in ("current", "2pi"):
            color, ls, lbl = _2PI_STYLE[tag]
            axes[0].plot(t, data["traces"][tag]["bright"], lw=2, ls=ls,
                         color=pf.theme_tune(color), label=f"bright — {lbl}")
            axes[0].plot(t, data["traces"][tag]["dark"], lw=2, ls=ls, alpha=0.55,
                         color=pf.theme_tune(color), label=f"dark — {lbl}")
        axes[0].set_xlabel(r"readout time ($\mu$s)", fontsize=14)
        axes[0].set_ylabel("PL (a.u.)", fontsize=14)
        axes[0].set_title("readout traces (bright vs dark)", fontsize=14)
        axes[0].minorticks_on()
        pf.place_legend(axes[0], fontsize=9)
        tags = ["current", "2pi"]
        x = np.arange(len(tags))
        c_vals = [data["contrast"][tag]["C"] for tag in tags]
        bars = axes[1].bar(x, c_vals, width=0.5,
                           color=[pf.theme_tune(_2PI_STYLE[t_][0]) for t_ in tags])
        for xi, tag, bar in zip(x, tags, bars):
            c = data["contrast"][tag]
            axes[1].text(xi, bar.get_height(), f"C={c['C']:.3f}\ns0={c['s0']:.3g}\ns1={c['s1']:.3g}",
                         ha="center", va="bottom", fontsize=10)
        axes[1].set_xticks(x, [_2PI_STYLE[t_][2] for t_ in tags], fontsize=11)
        axes[1].set_ylabel(r"contrast $(s_0-s_1)/s_0$", fontsize=14)
        axes[1].set_title("readout contrast", fontsize=14)
        axes[1].minorticks_on()
        fig.suptitle(f"Readout PL — units convention comparison (Doherty, "
                     f"B={data['field']:.0f} G)", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, data["contrast"]


def plot_pl_vs_b_2pi_comparison_result(
        data: dict, save_as: str | None = "pl_vs_b_2pi_doherty.png"):
    """Steady-state PL vs B, current vs 2pi (Doherty), with the ESLAC (~D_ES/mu_e ~ 507 G)
    and GSLAC (D_GS/mu_e = 1025 G) marked — the level-mixing features whose shape is
    convention-sensitive (mixing gaps scale, optical rates do not)."""
    fields = np.asarray(data["fields"], dtype=float)

    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        for tag in ("current", "2pi"):
            color, ls, lbl = _2PI_STYLE[tag]
            ax.plot(fields, data["pl"][tag], lw=2.5, ls=ls, color=pf.theme_tune(color),
                    label=lbl)
        for x, name in ((D_ES / P.MU_E, "ESLAC"), (P.D_GS / P.MU_E, "GSLAC")):
            if fields.min() <= x <= fields.max():
                ax.axvline(x, ls="dotted", color="grey", lw=1.5)
                ax.text(x, ax.get_ylim()[1], f" {name}", fontsize=10, color="grey",
                        va="top")
        ax.set_xlabel("B (G)", fontsize=15)
        ax.set_ylabel("PL (a.u.)", fontsize=15)
        ax.set_title("PL vs B — units convention comparison (Doherty)", fontsize=15)
        ax.minorticks_on()
        pf.place_legend(ax, fontsize=11)
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_energy_levels_2pi_comparison_result(
        data: dict, save_as: str | None = "energy_levels_2pi_doherty.png"):
    """GS eigen-energies vs B: current convention (solid) vs eig(2pi*H)/2pi (dashed) —
    they coincide to machine precision (``max_abs_diff`` in the title), the numerical proof
    that level positions and every frequency-domain observable are convention-immune.
    Returns ``(fig, summary)`` with the ``max_abs_diff``."""
    fields = np.asarray(data["fields"], dtype=float)
    summary = {"max_abs_diff": data["max_abs_diff"]}

    def build():
        fig, ax = plt.subplots(figsize=(11, 6))
        n = data["gs_current"].shape[1]
        for j in range(n):
            ax.plot(fields, data["gs_current"][:, j], lw=2,
                    color=pf.theme_tune(_LEVEL_PALETTE[j % len(_LEVEL_PALETTE)]),
                    label="current" if j == 0 else None)
            ax.plot(fields, data["gs_2pi"][:, j], lw=2.5, ls="--", alpha=0.7,
                    color=pf.theme_tune("magenta"),
                    label=r"eig$(2\pi H)/2\pi$" if j == 0 else None)
        ax.set_xlabel("B (G)", fontsize=15)
        ax.set_ylabel("E (MHz)", fontsize=15)
        ax.set_title("GS energy levels — convention invariance (Doherty)\n"
                     rf"max $|\Delta E|$ = {data['max_abs_diff']:.2e} MHz", fontsize=14)
        ax.minorticks_on()
        pf.place_legend(ax, fontsize=11)
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary


def _plot_coherence_2pi_comparison(t, signals, xlabel, title, save_as, expected=None):
    """Shared builder for the Ramsey/echo convention comparisons: standardized signals
    overlay + FFT overlay (with optional expected-frequency markers ``{label: freq}``)."""
    t = np.asarray(t, dtype=float)

    def build():
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
        for tag in ("current", "2pi"):
            color, ls, lbl = _2PI_STYLE[tag]
            axes[0].plot(t, stand(np.real(np.asarray(signals[tag]))), lw=2, ls=ls,
                         color=pf.theme_tune(color), label=lbl)
            pf.plot_fft(t, stand(np.real(np.asarray(signals[tag]))), ax=axes[1],
                        label=lbl, lw=2, fontsize=13)
        axes[0].set_xlabel(xlabel, fontsize=14)
        axes[0].set_ylabel("contrast (standardized)", fontsize=14)
        axes[0].minorticks_on()
        pf.place_legend(axes[0], fontsize=10)
        if expected:
            for lbl, f in expected.items():
                axes[1].axvline(f, ls="dotted", color="grey", lw=1.5)
                axes[1].text(f, axes[1].get_ylim()[1], f" {lbl}", fontsize=9,
                             color="grey", va="top", rotation=90)
        axes[1].set_title("FFT", fontsize=14)
        fig.suptitle(title, fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return fig
    return save_both_themes(build, save_as) if save_as else build()


def plot_ramsey_2pi_comparison_result(
        data: dict, save_as: str | None = "ramsey_2pi_doherty.png"):
    """Ramsey signal + FFT, current vs 2pi (Doherty). The fringe moves from the observable
    ``delta/2pi`` (current) to the physical ``delta`` (2pi-fixed) — markers show both
    eigenvalue predictions — while the T2* envelope (Lindblad-side) is unchanged."""
    freqs, _ = expected_fringes("Doherty", data["field"], data["drive"])
    expected = {}
    if freqs.size:
        expected = {f"expected {freqs[0]:.3g}": float(freqs[0]),
                    rf"$\times 2\pi$: {freqs[0] * 2 * np.pi:.3g}": float(freqs[0] * 2 * np.pi)}
    return _plot_coherence_2pi_comparison(
        data["free_times"], data["signals"], r"$\tau\ (\mu s)$",
        f"Ramsey — units convention comparison (Doherty, B={data['field']:.0f} G)",
        save_as, expected=expected)


def plot_spin_echo_2pi_comparison_result(
        data: dict, save_as: str | None = "spin_echo_2pi_doherty.png"):
    """Hahn-echo signal + FFT, current vs 2pi (Doherty). The decay time is Lindblad-side and
    must not change; any ESEEM modulation frequency scales by 2pi."""
    return _plot_coherence_2pi_comparison(
        data["echo_times"], data["signals"], r"echo time $2\tau$ ($\mu$s)",
        f"Spin echo — units convention comparison (Doherty, B={data['field']:.0f} G)",
        save_as)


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


def _resolvable_expected_fringes(model_label: str, field: float, drive: float,
                                 t: np.ndarray) -> np.ndarray:
    """Eigenvalue-predicted fringe frequencies (MHz, observable convention) that the sampled
    ``t`` grid can actually resolve (below Nyquist, above ~one period per record)."""
    freqs, _ = expected_fringes(model_label, field, drive)
    if freqs.size == 0:
        return freqs
    dt = float(np.mean(np.diff(t)))
    span = float(t[-1] - t[0])
    nyquist = 0.5 / dt if dt > 0 else np.inf
    f_min = 1.0 / span if span > 0 else 0.0
    return freqs[(freqs < nyquist) & (freqs > f_min)]


def _ramsey_fit_candidates(t, y, model_label: str, field: float, drive: float):
    """(name, func, param_names, guess) candidates for a Ramsey fringe.

    Physical models (see the README section "Analysis methods" and Tutorial 6): a single-detuning damped cosine
    (:func:`ramsey_decay`, Krantz 2019 Eq. (44)), a two-line FID (:func:`two_cos_decay`,
    Barry 2020 Sec. I.E) and decay-only null models. Fringe seeds come from the signal FFT
    with the eigenvalue prediction of :func:`core.protocols.analysis.expected_fringes` as
    fallback; ``T2*`` seeds from the envelope or ``T2_GS``.
    """
    amp = (np.max(y) - np.min(y)) / 2 or 1.0
    off = (np.max(y) + np.min(y)) / 2
    pred = _resolvable_expected_fringes(model_label, field, drive, t)
    fft_om = _fringe_frequency_guess(t, y)
    f0 = fft_om / (2 * np.pi) if fft_om else (pred[0] if pred.size else 0.1)
    f1 = pred[0] if pred.size else f0
    f2 = pred[1] if pred.size > 1 else f0
    tau0 = _decay_time_guess(t, y) or T2_GS
    return [
        ("ramsey_decay", ramsey_decay, ["A", "B", "T2s", "f", "phi"],
         [off, amp, tau0, f0, 0.0]),
        ("two_cos_decay", two_cos_decay, ["D", "a1", "f1", "a2", "f2", "T2s", "p"],
         [off, amp / 2, f1, amp / 2, f2, tau0, 1.0]),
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
    Fringe guesses are seeded from the signal FFT with the eigenvalue-predicted detunings
    (:func:`core.protocols.analysis.expected_fringes`) as fallback; ``T2*`` from the envelope."""
    entry = data["signals"][model_label]
    field, rabi = data["field"], data["rabi"]
    drive = data.get("drive", P.D_GS - P.MU_E * field)
    t = np.asarray(data["free_times"], dtype=float)
    y = stand(np.real(np.asarray(entry["signal"])))
    candidates = _ramsey_fit_candidates(t, y, model_label, field, drive)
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
    """Compare the zero-field and finite-field Ramsey fringe for one model.

    With a **retracked** drive this is a negative control: the drive follows the resonance, so
    the fringe stays at the (field-independent) hyperfine detuning and ``delta_f ~ 0`` — B is
    fundamentally not recoverable from the fringe (see the README section "Analysis methods" and Tutorial 6). With a
    **fixed** drive the fringe shift measures the field directly. Left panel overlays the two
    standardized signals vs ``tau``; middle their FFTs; right the complex spectrum difference.

    Returns ``(fig, summary)`` with the FFT-peak fringes (``f_zero``/``f_field``, MHz), their
    difference ``delta_f`` and ``B_inferred = 2*pi*delta_f/MU_E`` (the observable->constant
    units conversion of :func:`core.protocols.analysis.field_from_fringe`) next to the actual
    ``field``."""
    t0 = np.asarray(zero_data["free_times"], dtype=float)
    y0 = stand(np.real(np.asarray(zero_data["signals"][model_label]["signal"])))
    tf = np.asarray(field_data["free_times"], dtype=float)
    yf = stand(np.real(np.asarray(field_data["signals"][model_label]["signal"])))
    field = field_data["field"]
    retracked = bool(field_data.get("retrack_drive", True))
    drive = field_data.get("drive", P.D_GS - P.MU_E * field)
    f_zero, f_field = _fringe_mhz(t0, y0), _fringe_mhz(tf, yf)
    delta_f = f_field - f_zero
    diff = spectrum_difference(t0, y0, yf)
    f_peak = diff["f_peakdiff"] if diff else float("nan")
    summary = {"f_zero": f_zero, "f_field": f_field, "delta_f": delta_f,
               "B_inferred": field_from_fringe(f_field, f_zero), "field": float(field),
               "model": model_label, "retrack_drive": retracked,
               "f_peakdiff": f_peak, "area_diff": diff["area_diff"] if diff else float("nan"),
               "B_from_peakdiff": (field_from_fringe(f_peak, 0.0)
                                   if np.isfinite(f_peak) else float("nan"))}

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
        mode = ("retracked drive — negative control: B not recoverable" if retracked
                else "fixed drive")
        fig.suptitle(f"Ramsey 0-vs-field comparison — {model_label} "
                     f"(drive={drive:.1f} MHz, {mode})", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary


def _ramsey_fringe_fit_mhz(t, y, model_label, field, drive):
    """Fringe frequency (MHz, observable convention) from the best oscillatory candidate's
    ``f``/``f1``. Returns ``nan`` if the winning fits carry no oscillation (pure decay) or
    the fitted frequency falls outside the resolvable band (above Nyquist / below one period
    per record) — an oscillatory model fitting noise on a decay converges to such values."""
    dt = float(np.mean(np.diff(t)))
    span = float(t[-1] - t[0])
    nyquist = 0.5 / dt if dt > 0 else np.inf
    f_min = 1.0 / span if span > 0 else 0.0
    ranked = pf.best_fit(t, y, _ramsey_fit_candidates(t, y, model_label, field, drive))
    for r in ranked:
        for key in ("f", "f1"):
            if key in r["params"]:
                f = abs(r["params"][key][0])
                if f_min < f < nyquist:
                    return f
                return float("nan")
    return float("nan")


def plot_ramsey_field_sweep_result(zero_data: dict, field_datas: dict, model_label: str,
                                   save_as: str | None = "ramsey_field_sweep.png"):
    """Recover the applied B from **fixed-drive** Ramsey fringes across many fields.

    With the drive fixed at the zero-field resonance the addressed transition detunes by
    ``MU_E*B``, so the observable fringe follows the parameter-free theory line
    ``f(B) = f(0) + MU_E*B/2pi`` (see the README section "Units convention") and each field is
    inferred directly as ``B = 2pi*(f(B) - f(0))/MU_E``
    (:func:`core.protocols.analysis.field_from_fringe`) — no empirical slope calibration.
    A linear fit of fringe-vs-B is still drawn as a *consistency check*: its slope should
    reproduce ``MU_E/2pi`` (``slope_ratio ~ 1``).

    Passing retracked-drive datasets instead turns the figure into the negative control (the
    fringe stays ~hyperfine, the theory line does not describe the points and B is not
    recoverable); the suptitle flags which case the data encodes.

    Top row: temporal fringes, FFTs, fringe-vs-B with the theory line + linear fit. Bottom
    row: complex spectrum differences vs 0-field (supplementary), and inferred-vs-expected B.

    Returns ``(fig, summary)`` with ``slope``/``f0``/``slope_ratio`` (fit vs ``MU_E/2pi``),
    ``retrack_drive``, and a ``per_field`` list (``field``, ``f_fft``, ``f_fit``,
    ``f_peakdiff``, ``area_diff``, ``B_inferred``, ``B_expected``)."""
    def prep(d):
        t = np.asarray(d["free_times"], dtype=float)
        y = stand(np.real(np.asarray(d["signals"][model_label]["signal"])))
        return t, y

    retracked = bool(zero_data.get("retrack_drive", True))
    drive_of = {0.0: zero_data.get("drive", P.D_GS)}
    t0, y0 = prep(zero_data)
    sig_list = [(0.0, t0, y0)]
    for field, d in sorted(field_datas.items()):
        sig_list.append((float(field), *prep(d)))
        drive_of[float(field)] = d.get("drive", P.D_GS)

    pts, diffs = [], []
    for field, t, y in sig_list:
        diff = spectrum_difference(t0, y0, y)
        diffs.append((field, diff))
        pts.append((field, _fringe_mhz(t, y),
                    _ramsey_fringe_fit_mhz(t, y, model_label, field, drive_of[field]),
                    diff["f_peakdiff"] if diff else float("nan"),
                    diff["area_diff"] if diff else float("nan")))

    bs = np.array([p[0] for p in pts])
    fs = np.array([p[2] if np.isfinite(p[2]) else p[1] for p in pts])

    # Zero-field reference fringe for the exact inference. Only a *fitted* oscillation counts:
    # when the B=0 signal is a pure decay (no-HF, fixed drive) the FFT "peak" is envelope
    # leakage, and the true reference is 0.
    f_zero = pts[0][2] if np.isfinite(pts[0][2]) else 0.0
    theory_slope = P.MU_E / (2 * np.pi)  # MHz/G, parameter-free

    def _lin(x, yv):  # linear fit over the finite points; (nan, nan) if too few
        m = np.isfinite(yv)
        if m.sum() < 2:
            return float("nan"), float("nan")
        sl, ic = np.polyfit(x[m], yv[m], 1)
        return float(sl), float(ic)

    slope, f0 = _lin(bs, fs)
    good_slope = np.isfinite(slope) and slope != 0

    per_field = []
    for field, f_fft, f_fit, f_peak, area in pts:
        # only a fitted oscillation counts for the exact inference; an FFT bin on a pure
        # decay is envelope leakage (a fringe-less signal means detuning ~ 0)
        b_inf = (field_from_fringe(f_fit, f_zero) if np.isfinite(f_fit)
                 else (0.0 if field == 0.0 else float("nan")))
        per_field.append({
            "field": field, "f_fft": f_fft, "f_fit": f_fit, "f_peakdiff": f_peak,
            "area_diff": area, "B_expected": field, "B_inferred": b_inf})
    summary = {"slope": float(slope), "f0": float(f0), "model": model_label,
               "retrack_drive": retracked, "theory_slope": float(theory_slope),
               "slope_ratio": float(slope / theory_slope) if good_slope else float("nan"),
               "per_field": per_field}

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
        xx = np.linspace(bs.min(), bs.max(), 50)
        axes[0, 2].plot(xx, f_zero + theory_slope * xx, lw=2.5,
                        color=pf.theme_tune("forestgreen"),
                        label=rf"theory $f_0+\mu_e B/2\pi$ ({theory_slope:.3g} MHz/G)")
        if good_slope:
            axes[0, 2].plot(xx, slope * xx + f0, lw=2, ls="--",
                            color=pf.theme_tune("chocolate"),
                            label=f"linear fit: {slope:.3g} MHz/G "
                                  f"(ratio {summary['slope_ratio']:.3g})")
        pf.place_legend(axes[0, 2], fontsize=9)
        axes[0, 2].set_xlabel("B (G)", fontsize=13)
        axes[0, 2].set_ylabel("fringe (MHz)", fontsize=13)
        axes[0, 2].set_title("fringe vs B: theory line + fit check", fontsize=13)
        axes[0, 2].minorticks_on()
        for field, diff in diffs:
            if diff is None or field == 0.0:
                continue
            axes[1, 0].plot(diff["f"], diff["d_re"], lw=1.8, label=rf"$\Delta$Re {field:.0f}G")
            axes[1, 0].plot(diff["f"], diff["d_im"], lw=1.2, ls="--",
                            label=rf"$\Delta$Im {field:.0f}G")
            line, = axes[1, 1].plot(diff["f"], diff["d_complex_abs"], lw=1.8, label=f"{field:.0f}G")
            pks_f, pks_h = diff.get("peaks_f"), diff.get("peaks_h")
            if pks_f is not None and len(pks_f):
                axes[1, 1].plot(pks_f[:3], pks_h[:3], "v", ms=7, color=line.get_color())
        for ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlim(-5, 5)
            ax.set_xlabel("Frequency (MHz)", fontsize=13)
            ax.minorticks_on()
        axes[1, 0].set_title(r"$\Delta$Re / $\Delta$Im vs 0-field (supplementary)", fontsize=13)
        axes[1, 1].set_title(r"$|F(B)-F(0)|$ ($\blacktriangledown$ peaks)", fontsize=13)
        pf.place_legend(axes[1, 0], fontsize=8)
        pf.place_legend(axes[1, 1], fontsize=8)
        b_inf = np.array([r["B_inferred"] for r in per_field])
        axes[1, 2].plot(bs, bs, lw=2, color=pf.theme_tune("forestgreen"), label="B expected")
        axes[1, 2].plot(bs, b_inf, "o", ms=9, color=pf.theme_tune("dodgerblue"),
                        label=r"$B = 2\pi(f - f_0)/\mu_e$")
        axes[1, 2].set_xlabel("B applied (G)", fontsize=13)
        axes[1, 2].set_ylabel("B inferred (G)", fontsize=13)
        axes[1, 2].set_title("field inference (fixed drive)", fontsize=13)
        axes[1, 2].minorticks_on()
        pf.place_legend(axes[1, 2], fontsize=9)
        mode = "retracked drive — negative control" if retracked else "fixed drive"
        fig.suptitle(f"Ramsey field sweep — {model_label} ({mode})", fontsize=15)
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
    """(name, func, param_names, guess) candidates for a Hahn-echo decay.

    Physical models (see the README section "Analysis methods" and Tutorial 7): the stretched-exponential envelope
    (:func:`echo_decay`, Barry 2020 Eq. (13)) with a plain exponential as the p = 1 null
    model, plus the ESEEM-modulated form (:func:`eseem_echo`, Rowan-Hahn-Mims 1965) whose
    modulation frequency seeds from the FFT peak. ``T2`` seeds from the Lindblad ``T2_GS``."""
    amp = (np.max(y) - np.min(y)) or 1.0
    off = float(np.min(y))
    om0 = _fringe_frequency_guess(t, y)
    f_m0 = om0 / (2 * np.pi) if om0 else 0.5
    return [
        ("echo_decay", echo_decay, ["A", "B", "T2", "p"], [off, amp, T2_GS, 1.0]),
        ("eseem_echo", eseem_echo, ["A", "A_m", "t_m", "f_m", "phi", "T2", "p"],
         [amp, 0.1 * amp, T2_GS, f_m0, 0.0, T2_GS, 1.0]),
        ("expo", expo, ["A", "tau", "D"], [amp, T2_GS, off]),
    ]


def plot_spin_echo_result(data: dict, fit: bool = True, save_as: str | None = "spin_echo.png"):
    """Hahn-echo decay vs total echo time per model. With ``fit=True`` a best-of-many fit is run
    per curve (stretched envelope / ESEEM-modulated / plain exponential; see
    :func:`_spin_echo_candidates`) and the lowest reduced-chi-square model is overlaid. The
    fitted ``T2`` compares directly to the Lindblad ``T2_GS`` — in these Markovian models the
    echo cannot decay slower than that (the README section "Analysis methods" and Tutorial 7). The returned ``fits``
    dict is ``{label: {"model", "r2", "params"}}``. With ``fit=False`` the raw curves are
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
    with the echo candidate set (stretched envelope / ESEEM-modulated / plain exponential), show
    the ``top_n`` best (lowest reduced chi-square) side by side, plus a final polynomial
    (truncated Taylor series) panel. Returns ``(fig, ranked)``."""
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
    """Echo observables vs magnetic field: T2 and (when present) the ESEEM modulation.

    The echo refocuses static detunings, so unlike Ramsey it carries **no** fringe at the
    electron detuning and no B can be inferred from a fringe slope. What remains per field
    (see the README section "Analysis methods" and Tutorial 7): the decay time ``T2`` — in these Lindblad models
    expected to stay at the Markovian ``T2_GS`` at every field — and, if the ESEEM candidate
    wins the ranking with meaningful amplitude, the envelope-modulation frequency ``f_m``
    (nuclear-transition scale, Rowan-Hahn-Mims 1965).

    Returns ``(fig, summary)`` with a ``per_field`` list (``field``, ``T2``, ``p``, ``r2``,
    ``best`` fit name, ``f_mod`` = ESEEM frequency or ``nan``, ``mod_depth`` =
    ``|A_m/A|`` or ``nan``, ``f_fft``)."""
    def prep(d):
        t = np.asarray(d["echo_times"], dtype=float)
        y = np.real(np.asarray(d["signals"][model_label]))
        return t, y

    t0, y0 = prep(zero_data)
    sig_list = [(0.0, t0, y0)]
    for field, d in sorted(field_datas.items()):
        sig_list.append((float(field), *prep(d)))

    per_field = []
    for field, t, y in sig_list:
        ranked = pf.best_fit(t, y, _spin_echo_candidates(t, y))
        best = ranked[0] if ranked else None
        row = {"field": field, "T2": float("nan"), "p": float("nan"), "r2": float("nan"),
               "best": "—", "f_mod": float("nan"), "mod_depth": float("nan"),
               "f_fft": _fringe_mhz(t, y)}
        if best:
            params = best["params"]
            row["best"], row["r2"] = best["name"], best["r2"]
            t2_pair = params.get("T2") or params.get("tau")
            row["T2"] = float(t2_pair[0]) if t2_pair else float("nan")
            row["p"] = float(params["p"][0]) if "p" in params else float("nan")
            if best["name"] == "eseem_echo":
                row["f_mod"] = abs(float(params["f_m"][0]))
                a, a_m = float(params["A"][0]), float(params["A_m"][0])
                row["mod_depth"] = abs(a_m / a) if a else float("nan")
        per_field.append(row)
    summary = {"model": model_label, "t2_lindblad": float(T2_GS), "per_field": per_field}

    bs = np.array([r["field"] for r in per_field])
    t2s = np.array([r["T2"] for r in per_field])
    fmods = np.array([r["f_mod"] for r in per_field])
    depths = np.array([r["mod_depth"] for r in per_field])

    def build():
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for field, t, y in sig_list:
            axes[0].plot(t, y, lw=2, label=f"{field:.0f} G")
        axes[0].set_xlabel(r"echo time $2\tau$ ($\mu$s)", fontsize=14)
        axes[0].set_ylabel("contrast (a.u.)", fontsize=14)
        axes[0].set_title("Echo decays", fontsize=14)
        axes[0].minorticks_on()
        pf.place_legend(axes[0], fontsize=9)
        axes[1].plot(bs, t2s, "o", ms=9, color=pf.theme_tune("dodgerblue"),
                     label=r"fitted $T_2$")
        axes[1].axhline(T2_GS, ls="--", lw=2, color=pf.theme_tune("forestgreen"),
                        label=rf"Lindblad $T_2$ = {T2_GS:g} $\mu$s")
        axes[1].set_xlabel("B (G)", fontsize=14)
        axes[1].set_ylabel(r"$T_2$ ($\mu$s)", fontsize=14)
        axes[1].set_title(r"$T_2$ vs B (echo cannot exceed Lindblad $T_2$)", fontsize=13)
        axes[1].minorticks_on()
        pf.place_legend(axes[1], fontsize=10)
        ax_f = axes[2]
        has_mod = np.isfinite(fmods).any()
        if has_mod:
            ax_f.plot(bs, fmods, "o", ms=9, color=pf.theme_tune("mediumpurple"),
                      label=r"ESEEM $f_m$")
            ax_d = ax_f.twinx()
            ax_d.plot(bs, depths, "s", ms=7, color=pf.theme_tune("chocolate"))
            ax_d.set_ylabel(r"modulation depth $|A_m/A|$",
                            color=pf.theme_tune("chocolate"), fontsize=12)
            pf.place_legend(ax_f, fontsize=10)
        else:
            ax_f.text(0.5, 0.5, "no ESEEM modulation resolved\n(best fits are pure decays)",
                      ha="center", va="center", transform=ax_f.transAxes, fontsize=12)
        ax_f.set_xlabel("B (G)", fontsize=14)
        ax_f.set_ylabel(r"$f_m$ (MHz)", fontsize=14)
        ax_f.set_title("echo envelope modulation (ESEEM)", fontsize=13)
        ax_f.minorticks_on()
        fig.suptitle(f"Spin echo field sweep — {model_label}", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig
    fig = save_both_themes(build, save_as) if save_as else build()
    return fig, summary

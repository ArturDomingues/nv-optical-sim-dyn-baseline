"""In-notebook eigenstate tables.

Renders the ``state_table`` from :func:`compute_energy_levels` as a Markdown/LaTeX table for quick
on-screen inspection, mirroring the column layout of the compiled ``Tables/*.tex`` files
(``B | E_1 | ... | E_n``) WITHOUT reading from or writing to ``Tables/``. GS and ES eigenstates are
laid out as ``E_1..E_n`` left to right (GS first, then ES), matching the dissertation tables.
"""

from __future__ import annotations

import numpy as np

from core.constants import A_GS, A_PAR, D_GS, MU_E, T2_GS


def state_table_markdown(data: dict, decimals: int = 1) -> str:
    """Build a Markdown table string from a ``compute_energy_levels`` payload. ``|`` inside the
    LaTeX ket labels is escaped so the Markdown table columns stay intact."""
    rows = data.get("state_table", [])
    if not rows:
        return ""
    n_gs, n_es = len(rows[0]["GS"]), len(rows[0]["ES"])
    headers = ["B (G)"] + [rf"$E_{{{i + 1}}}$" for i in range(n_gs + n_es)]

    def esc(cell: str) -> str:
        return cell.replace("|", r"\|")

    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        cells = [f"{r['B']:.{decimals}f}"] + [esc(c) for c in (r["GS"] + r["ES"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def show_state_table(data: dict, caption: str | None = None, decimals: int = 1) -> None:
    """Display the eigenstate table inline in a notebook (via ``IPython.display.Markdown``).
    ``caption`` defaults to the model name from ``data``."""
    from IPython.display import Markdown, display

    if caption is None:
        caption = f"Eigenstate compositions — {data.get('model', '')} model"
    md = f"**{caption}**\n\n" + state_table_markdown(data, decimals=decimals)
    display(Markdown(md))


def _fmt_pair(pair: tuple[float, float] | None) -> str:
    """Format a fitted ``(value, std_error)`` pair as ``value ± error``; ``—`` when absent."""
    if pair is None:
        return "—"
    val, err = pair
    return f"{val:.4g} ± {err:.2g}"


def fit_comparison_table_markdown(title: str, rows: list[tuple[str, str, str, str, str]],
                                  first_col: str = "Model") -> str:
    """Markdown table comparing the value put into the simulation (``Expected``) against the value
    recovered from the fit (``Calculated``), with a column naming each parameter's physical meaning.
    Each row is ``(label, parameter, meaning, expected, calculated)``; ``first_col`` names the first
    column (e.g. ``"Model"`` or ``"Function"``).
    """
    headers = [first_col, "Parameter", "Physical meaning", "Expected", "Calculated"]

    def esc(cell) -> str:  # `|` inside a cell would break the Markdown columns
        return str(cell).replace("|", r"\|")

    lines = [f"**{title}**", "",
             "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return "\n".join(lines)


# Physical meaning of each fit-model parameter (keyed by function name + param name), used to
# annotate the fit tables. Falls back to "—" for unknown combinations.
_PARAM_MEANING: dict[tuple[str, str], str] = {
    ("damp_cos", "A"): "fringe amplitude (contrast)",
    ("damp_cos", "om"): "fringe angular freq (rad/µs; hyperfine/detuning)",
    ("damp_cos", "phi"): "phase offset",
    ("damp_cos", "tau"): "$T_2^*$ dephasing time (µs)",
    ("damp_cos", "D"): "baseline offset",
    ("damp_sin", "A"): "fringe amplitude (contrast)",
    ("damp_sin", "om"): "fringe angular freq (rad/µs; hyperfine/detuning)",
    ("damp_sin", "phi"): "phase offset",
    ("damp_sin", "tau"): "$T_2^*$ dephasing time (µs)",
    ("damp_sin", "D"): "baseline offset",
    ("beat2", "A"): "beat amplitude",
    ("beat2", "om1"): "beat angular freq 1 (rad/µs)",
    ("beat2", "om2"): "beat angular freq 2 (rad/µs)",
    ("beat2", "tau"): "$T_2^*$ envelope time (µs)",
    ("beat2", "D"): "baseline offset",
    ("expo", "A"): "amplitude",
    ("expo", "tau"): "decay time ($T_2$/$T_2^*$, µs)",
    ("expo", "D"): "baseline offset",
    ("stretched_exp", "A"): "amplitude",
    ("stretched_exp", "tau"): "decay time (µs)",
    ("stretched_exp", "beta"): "stretch exponent",
    ("stretched_exp", "D"): "baseline offset",
    ("lorent", "x0"): "resonance center (MHz)",
    ("lorent", "gam"): "HWHM linewidth (MHz)",
    ("lorent", "A"): "dip area / amplitude",
    ("lorent", "D"): "baseline",
    ("gen_gauss", "mu"): "resonance center (MHz)",
    ("gen_gauss", "alp"): "width parameter",
    ("gen_gauss", "bet"): "shape exponent",
    ("gen_gauss", "A"): "amplitude",
    ("gen_gauss", "D"): "baseline",
}


def _param_meaning(func: str, param: str) -> str:
    """Physical meaning of fit parameter ``param`` of model ``func`` (``—`` if unknown)."""
    return _PARAM_MEANING.get((func, param), "—")


def _ramsey_apar(model_label: str) -> float:
    """Parallel hyperfine coupling (MHz) — expected Ramsey fringe at B=0 for the given model."""
    return A_PAR[0] if model_label == "Duarte" else A_GS[0]


def show_ramsey_table(data: dict, fits: dict, decimals: int = 4) -> None:
    """Render a Ramsey expected-vs-fitted parameter table inline (Markdown), mirroring
    :func:`show_state_table`. Expected values are the simulation inputs (``B`` and ``f_res``=
    ``MU_E*B`` and the Rabi frequency); calculated values come from ``fits[model]`` (``B_fit``,
    ``f_res``, ``tau``). T2 has no simulation input (measured-only) so its Expected cell is ``—``.
    """
    from IPython.display import Markdown, display

    field, rabi = float(data["field"]), float(data["rabi"])
    f_res_exp = MU_E * field
    rows = []
    for model, fit in fits.items():
        rows.append((model, "B (G)", "applied static field",
                     f"{field:.{decimals}g}", _fmt_pair(fit.get("B_fit"))))
        rows.append((model, "f_res (MHz)", "fringe / resonant freq",
                     f"{f_res_exp:.{decimals}g}", _fmt_pair(fit.get("f_res"))))
        rows.append((model, r"$\Omega_r$ (MHz)", "Rabi frequency",
                     f"{rabi:.{decimals}g}", "—"))
        rows.append((model, r"$T_2^*$ ($\mu$s)", "dephasing time",
                     f"{T2_GS:.{decimals}g}", _fmt_pair(fit.get("tau"))))
    display(Markdown(fit_comparison_table_markdown("Ramsey — expected vs fitted", rows)))


def show_ramsey_fit_table(data: dict, model_label: str, ranked: list, top_n: int = 2,
                          decimals: int = 4) -> None:
    """Render, for one model, a per-candidate Ramsey fit table (the ``top_n`` best from
    :func:`plot_ramsey_best_fits_result`'s ``ranked``): each candidate function's fitted params with
    Expected (fringe ``om`` → ``2*pi*A_parallel`` for HF / ``2*pi*MU_E*B``; ``tau`` → ``T2_GS``;
    others ``—``) vs Calculated, plus an R² row. Mirrors :func:`show_state_table` (Markdown)."""
    from IPython.display import Markdown, display

    field = float(data["field"])
    has_hf = bool(data["signals"][model_label]["has_hyperfine"])
    apar = _ramsey_apar(model_label)
    om_exp = 2 * np.pi * (apar if has_hf else MU_E * field)
    expected = {"om": f"{om_exp:.{decimals}g}", "om1": f"{om_exp:.{decimals}g}",
                "tau": f"{T2_GS:.{decimals}g}"}
    rows = []
    for r in ranked[:top_n]:
        for p in r["param_names"]:
            rows.append((r["name"], p, _param_meaning(r["name"], p),
                         expected.get(p, "—"), _fmt_pair(r["params"][p])))
        rows.append((r["name"], "$R^2$", "goodness of fit", "—", f"{r['r2']:.4f}"))
    title = f"Ramsey best fits — {model_label} (B={field:.0f} G), candidates ranked by reduced $\\chi^2$"
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Function")))


def show_odmr_fit_table(data: dict, fits: dict, decimals: int = 5) -> None:
    """Render the ODMR dip-center expected-vs-fitted table inline (Markdown). Expected centers are
    the Zeeman resonances ``D_GS ∓ MU_E*B``; calculated centers are the fitted ``x0`` (Lorentzian)
    or ``mu`` (generalized Gaussian) per dip, from :func:`plot_odmr_fit_result` (keys like
    ``p1_lorent`` / ``p2_gauss``)."""
    from IPython.display import Markdown, display

    field = float(data["field"])
    expected = {"p1": D_GS - MU_E * field, "p2": D_GS + MU_E * field}
    meaning = {"p1": r"lower Zeeman dip $D_{GS}-\mu_e B$ (MHz)",
               "p2": r"upper Zeeman dip $D_{GS}+\mu_e B$ (MHz)"}
    rows = []
    for key, fit in fits.items():
        peak, _, kind = key.partition("_")
        center = fit.get("x0") if "x0" in fit else fit.get("mu")
        exp = f"{expected.get(peak, float('nan')):.{decimals}g}"
        rows.append((kind, f"{peak} center (MHz)", meaning.get(peak, "dip center"),
                     exp, _fmt_pair(center)))
    display(Markdown(fit_comparison_table_markdown("ODMR — expected vs fitted dip centers", rows)))


def show_spin_echo_table(data: dict, fits: dict, decimals: int = 4) -> None:
    """Render the spin-echo best-fit summary inline (Markdown): per model the winning function, R²
    and its fitted params (``tau`` shown against the expected ``T2_GS``, other params ``—``).
    Informational only — the echo physics interpretation is pending (the user will choose what to
    extract once the technique is settled)."""
    from IPython.display import Markdown, display

    rows = []
    for model, fit in fits.items():
        name = fit.get("model", "—")
        rows.append((model, "model", "winning fit function", "—", name))
        rows.append((model, "$R^2$", "goodness of fit", "—", f"{fit.get('r2', float('nan')):.4f}"))
        for p, pair in fit.get("params", {}).items():
            expected = f"{T2_GS:.{decimals}g}" if p == "tau" else "—"
            rows.append((model, p, _param_meaning(name, p), expected, _fmt_pair(pair)))
    title = "Spin echo — best-fit summary (informational; interpretation pending)"
    display(Markdown(fit_comparison_table_markdown(title, rows)))


def _num(x: float | None, decimals: int = 4) -> str:
    """Format a plain float as ``%g`` (``—`` for None/NaN)."""
    try:
        xf = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(xf) else f"{xf:.{decimals}g}"


def show_spin_echo_fit_table(data: dict, model_label: str, ranked: list, top_n: int = 2,
                             decimals: int = 4) -> None:
    """Per-model spin-echo best-fit table (the ``top_n`` candidates from
    :func:`plot_spin_echo_best_fits_result`): each function's params (with physical meaning),
    Expected (``tau`` → ``T2_GS``; others ``—``) vs Calculated, plus R². Informational only."""
    from IPython.display import Markdown, display

    field = float(data["field"])
    expected = {"tau": f"{T2_GS:.{decimals}g}"}
    rows = []
    for r in ranked[:top_n]:
        for p in r["param_names"]:
            rows.append((r["name"], p, _param_meaning(r["name"], p),
                         expected.get(p, "—"), _fmt_pair(r["params"][p])))
        rows.append((r["name"], "$R^2$", "goodness of fit", "—", f"{r['r2']:.4f}"))
    title = f"Spin echo best fits — {model_label} (B={field:.0f} G), ranked by reduced $\\chi^2$"
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Function")))


def show_ramsey_field_table(summary: dict, model_label: str | None = None,
                            decimals: int = 4) -> None:
    """Render the Ramsey 0-vs-field inference table from
    :func:`plot_ramsey_field_sweep_result`'s ``summary``: per field the fringe (FFT and fit) and the
    field inferred from the empirical fringe-vs-B slope, vs the expected field; plus the measured
    slope and the proportionality constant ``slope/μₑ``."""
    from IPython.display import Markdown, display

    rows = []
    for r in summary["per_field"]:
        lbl = f"{r['field']:.0f} G"
        rows.append((lbl, "fringe FFT (MHz)", "FFT-peak fringe", "—", _num(r.get("f_fft"))))
        rows.append((lbl, "fringe fit (MHz)", "best-fit fringe", "—", _num(r.get("f_fit"))))
        rows.append((lbl, "B (G)", r"field from fringe slope $(f-f_0)/$slope",
                     _num(r.get("B_expected")), _num(r.get("B_from_slope"))))
        rows.append((lbl, "Δ-peak (MHz)", "freq of max |F(B)-F(0)| (▼ on plot)",
                     "—", _num(r.get("f_peakdiff"))))
        rows.append((lbl, "B (G, from Δ-peak)", "field from Δ-peak-freq-vs-B slope",
                     _num(r.get("B_expected")), _num(r.get("B_from_peakfreq"))))
        rows.append((lbl, "∫|ΔF|", "integrated spectrum change vs 0-field", "—",
                     _num(r.get("area_diff"))))
        rows.append((lbl, "B (G, from area)", "field from ∫|ΔF|-vs-B slope",
                     _num(r.get("B_expected")), _num(r.get("B_from_diff"))))
    rows.append(("all", "slope (MHz/G)", "fringe-vs-B slope", "—", _num(summary.get("slope"))))
    rows.append(("all", r"slope/$\mu_e$", "proportionality constant", "—",
                 _num(summary.get("slope_over_mu_e"))))
    rows.append(("all", "Δ-peak slope (MHz/G)", "Δ-peak-freq-vs-B slope", "—",
                 _num(summary.get("slope_peak"))))
    rows.append(("all", "slope_area (/G)", "spectral-change-vs-B slope", "—",
                 _num(summary.get("slope_area"))))
    title = f"Ramsey field inference{(' — ' + model_label) if model_label else ''} (fringe ∝ μₑB)"
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Field")))


def show_ramsey_comparison_table(summary: dict, decimals: int = 4) -> None:
    """Render the pairwise 0-vs-B Ramsey comparison (from
    :func:`plot_ramsey_field_comparison_result`) as a Markdown table instead of a bare print: the
    0-field and field fringes, their shift and the single-peak B, plus the full-spectrum-difference
    metrics (Δ-peak frequency, integrated |ΔF|)."""
    from IPython.display import Markdown, display

    field = summary.get("field", float("nan"))
    rows = [
        ("fringe", "f0 (MHz)", "0-field FFT-peak fringe", "—", _num(summary.get("f_zero"))),
        ("fringe", "fB (MHz)", "field FFT-peak fringe", "—", _num(summary.get("f_field"))),
        ("fringe", "Δf (MHz)", "fringe shift fB−f0", "—", _num(summary.get("delta_f"))),
        ("fringe", "B (G)", r"field from $\Delta f/\mu_e$", _num(field),
         _num(summary.get("B_inferred"))),
        ("spectrum", "Δ-peak (MHz)", "freq of max |F(B)−F(0)|", "—",
         _num(summary.get("f_peakdiff"))),
        ("spectrum", "B (G, from Δ-peak)", "field from Δ-peak freq (assumes f≈μₑB; "
         "needs a multi-field sweep for absolute B)", _num(field),
         _num(summary.get("B_from_peakdiff"))),
        ("spectrum", "∫|ΔF|", "integrated spectrum change (amplitude ∝ B)", "—",
         _num(summary.get("area_diff"))),
    ]
    title = f"Ramsey 0-vs-B comparison — {summary.get('model', '')} (actual B={field:.0f} G)"
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Quantity")))


def show_spin_echo_field_table(summary: dict, model_label: str | None = None,
                               decimals: int = 4) -> None:
    """Render the spin-echo 0-vs-field table from :func:`plot_spin_echo_field_sweep_result`. T2 (the
    decay time) is the observable and needs **no** 0-field comparison; any oscillation fringe is
    compared to the 0-field reference like Ramsey (field from the fringe-vs-B slope)."""
    from IPython.display import Markdown, display

    rows = []
    for r in summary["per_field"]:
        lbl = f"{r['field']:.0f} G"
        rows.append((lbl, r"$T_2$ ($\mu$s)", "decay time (no 0-field comparison needed)",
                     f"{T2_GS:.{decimals}g}", _num(r.get("tau"))))
        rows.append((lbl, "fringe fit (MHz)", "best-fit fringe (vs 0-field)", "—",
                     _num(r.get("f_fit"))))
        rows.append((lbl, "B (G)", r"field from slope $(f-f_0)/$slope",
                     _num(r.get("B_expected")), _num(r.get("B_from_slope"))))
        rows.append((lbl, "∫|ΔF|", "integrated spectrum change vs 0-field", "—",
                     _num(r.get("area_diff"))))
    rows.append(("all", "slope (MHz/G)", "fringe-vs-B slope", "—", _num(summary.get("slope"))))
    title = f"Spin echo field inference{(' — ' + model_label) if model_label else ''}"
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Field")))


def show_odmr_field_table(field: float, fits: dict, decimals: int = 5) -> None:
    """Render the applied field inferred from the ODMR dip split: from the two fitted Zeeman dip
    centers (``p1``/``p2`` of :func:`plot_odmr_fit_result`), ``B = (f₊ − f₋)/(2 μₑ)``, compared to the
    expected ``field``. Done for each lineshape (Lorentzian, generalized Gaussian). Single-dip (B=0)
    → ``—`` (no split)."""
    from IPython.display import Markdown, display

    field = float(field)
    rows = []
    for kind in ("lorent", "gauss"):
        lo, hi = fits.get(f"p1_{kind}"), fits.get(f"p2_{kind}")
        b_inf = "—"
        if lo and hi:
            x_lo = lo.get("x0") or lo.get("mu")
            x_hi = hi.get("x0") or hi.get("mu")
            if x_lo and x_hi:
                b_inf = _num((x_hi[0] - x_lo[0]) / (2 * MU_E))
        rows.append((kind, "B (G)", r"field from dip split $(f_+-f_-)/(2\mu_e)$",
                     f"{field:.{decimals}g}", b_inf))
    display(Markdown(fit_comparison_table_markdown(
        f"ODMR field from dip split (B={field:.0f} G)", rows, first_col="Lineshape")))


def show_benchmark_table(data: dict) -> None:
    """Render the benchmark timings as a Markdown table (serial vs parallel mean ± std, and the
    parallel speed-up) instead of plain printed text, with the platform the timings were produced on.
    The serial/parallel ratio is OS-dependent (process spawn vs fork), so the platform is stated."""
    from IPython.display import Markdown, display

    system = data.get("platform_system", "unknown")
    plat = data.get("platform", "unknown")
    levels = {"no-HF": "7-level", "Doherty": "14-level", "Duarte": "14-level",
              "Magaletti": "14-level"}
    headers = ["Model", "Levels", "Serial (s)", "Parallel (s)", "Speed-up"]
    lines = [f"**Benchmark timings — platform: {system}** (`{plat}`)  ",
             f"runs={data.get('runs', '?')}, repeats={data.get('repeats', '?')}",
             "",
             "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for label, r in data["results"].items():
        seq = f"{r['seq_mean']:.3f} ± {r['seq_std']:.3f}"
        par = f"{r['par_mean']:.3f} ± {r['par_std']:.3f}"
        speedup = f"{r['seq_mean'] / r['par_mean']:.2f}×" if r["par_mean"] else "—"
        lines.append("| " + " | ".join([label, levels.get(label, "?"), seq, par, speedup]) + " |")
    display(Markdown("\n".join(lines)))

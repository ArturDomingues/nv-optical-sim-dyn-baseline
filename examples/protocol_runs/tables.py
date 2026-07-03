"""In-notebook eigenstate tables.

Renders the ``state_table`` from :func:`compute_energy_levels` as a Markdown/LaTeX table for quick
on-screen inspection, mirroring the column layout of the compiled ``Tables/*.tex`` files
(``B | E_1 | ... | E_n``) WITHOUT reading from or writing to ``Tables/``. GS and ES eigenstates are
laid out as ``E_1..E_n`` left to right (GS first, then ES), matching the dissertation tables.
"""

from __future__ import annotations

import numpy as np

from core.constants import D_GS, MU_E, T2_GS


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
    ("ramsey_decay", "A"): "baseline offset",
    ("ramsey_decay", "B"): "fringe amplitude (contrast)",
    ("ramsey_decay", "T2s"): "$T_2^*$ dephasing time (µs)",
    ("ramsey_decay", "f"): "fringe freq (MHz; drive–transition detuning /2π)",
    ("ramsey_decay", "phi"): "phase offset",
    ("two_cos_decay", "D"): "envelope baseline",
    ("two_cos_decay", "a1"): "line-1 fringe amplitude",
    ("two_cos_decay", "f1"): "line-1 fringe freq (MHz; detuning /2π)",
    ("two_cos_decay", "a2"): "line-2 fringe amplitude",
    ("two_cos_decay", "f2"): "line-2 fringe freq (MHz; detuning /2π)",
    ("two_cos_decay", "T2s"): "$T_2^*$ dephasing time (µs)",
    ("two_cos_decay", "p"): "stretch exponent (noise origin)",
    ("echo_decay", "A"): "baseline offset",
    ("echo_decay", "B"): "decay amplitude",
    ("echo_decay", "T2"): "$T_2$ coherence time (µs)",
    ("echo_decay", "p"): "stretch exponent (noise origin)",
    ("eseem_echo", "A"): "unmodulated echo amplitude",
    ("eseem_echo", "A_m"): "ESEEM modulation amplitude",
    ("eseem_echo", "t_m"): "modulation damping time (µs)",
    ("eseem_echo", "f_m"): "ESEEM modulation freq (MHz; nuclear-transition scale)",
    ("eseem_echo", "phi"): "modulation phase",
    ("eseem_echo", "T2"): "$T_2$ coherence time (µs)",
    ("eseem_echo", "p"): "stretch exponent (noise origin)",
    ("damp_cos", "A"): "fringe amplitude (contrast)",
    ("damp_cos", "om"): "fringe angular freq (rad/µs = detuning in constant units)",
    ("damp_cos", "phi"): "phase offset",
    ("damp_cos", "tau"): "$T_2^*$ dephasing time (µs)",
    ("damp_cos", "D"): "baseline offset",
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


def show_ramsey_table(data: dict, fits: dict, decimals: int = 4) -> None:
    """Render a Ramsey expected-vs-fitted parameter table inline (Markdown), mirroring
    :func:`show_state_table`. Expected fringe values come from the eigenvalue prediction
    (:func:`core.protocols.analysis.expected_fringes`, already in the observable /2π
    convention); calculated values come from ``fits[model]`` (``f_fringe``, ``tau``, and
    ``B_fixed_drive`` — the latter only physically meaningful when the drive was fixed,
    which the table states)."""
    from IPython.display import Markdown, display

    from core.protocols.analysis import expected_fringes

    field, rabi = float(data["field"]), float(data["rabi"])
    drive = float(data.get("drive", D_GS - MU_E * field))
    retracked = bool(data.get("retrack_drive", True))
    b_note = ("field estimate (drive retracked → not meaningful)" if retracked
              else "field from fixed-drive detuning |om|/μₑ")
    rows = []
    for model, fit in fits.items():
        freqs, _ = expected_fringes(model, field, drive)
        f_exp = f"{freqs[0]:.{decimals}g}" if freqs.size else "—"
        if fit is None:
            fit = {}
        rows.append((model, "f_fringe (MHz)", "fringe = detuning/2π (eigenvalue prediction)",
                     f_exp, _fmt_pair(fit.get("f_fringe"))))
        rows.append((model, "B (G)", b_note,
                     f"{field:.{decimals}g}" if not retracked else "—",
                     _fmt_pair(fit.get("B_fixed_drive"))))
        rows.append((model, r"$\Omega_r$ (rad/µs)", "angular Rabi frequency",
                     f"{rabi:.{decimals}g}", "—"))
        rows.append((model, r"$T_2^*$ ($\mu$s)", "dephasing time (Lindblad $T_2$)",
                     f"{T2_GS:.{decimals}g}", _fmt_pair(fit.get("tau"))))
    display(Markdown(fit_comparison_table_markdown("Ramsey — expected vs fitted", rows)))


def show_ramsey_fit_table(data: dict, model_label: str, ranked: list, top_n: int = 2,
                          decimals: int = 4) -> None:
    """Render, for one model, a per-candidate Ramsey fit table (the ``top_n`` best from
    :func:`plot_ramsey_best_fits_result`'s ``ranked``): each candidate function's fitted
    params with Expected values (fringes ``f``/``f1``/``f2`` from the eigenvalue prediction
    of :func:`core.protocols.analysis.expected_fringes`; decay times from ``T2_GS``; others
    ``—``) vs Calculated, plus an R² row. Mirrors :func:`show_state_table` (Markdown)."""
    from IPython.display import Markdown, display

    from core.protocols.analysis import expected_fringes

    field = float(data["field"])
    drive = float(data.get("drive", D_GS - MU_E * field))
    freqs, _ = expected_fringes(model_label, field, drive)
    f1 = f"{freqs[0]:.{decimals}g}" if freqs.size else "—"
    f2 = f"{freqs[1]:.{decimals}g}" if freqs.size > 1 else f1
    expected = {"f": f1, "f1": f1, "f2": f2,
                "T2s": f"{T2_GS:.{decimals}g}", "tau": f"{T2_GS:.{decimals}g}"}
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
    """Render the spin-echo best-fit summary inline (Markdown): per model the winning function,
    R² and its fitted params. Decay times (``T2``/``tau``) are compared against the Lindblad
    ``T2_GS`` — the echo cannot exceed it under Markovian dephasing (see
    the README section "Analysis methods" and Tutorial 7); other params have no simulation input (``—``)."""
    from IPython.display import Markdown, display

    rows = []
    for model, fit in fits.items():
        name = fit.get("model", "—")
        rows.append((model, "model", "winning fit function", "—", name))
        rows.append((model, "$R^2$", "goodness of fit", "—", f"{fit.get('r2', float('nan')):.4f}"))
        for p, pair in fit.get("params", {}).items():
            expected = f"{T2_GS:.{decimals}g}" if p in ("tau", "T2") else "—"
            rows.append((model, p, _param_meaning(name, p), expected, _fmt_pair(pair)))
    title = "Spin echo — best-fit summary ($T_2$ expected at the Lindblad limit)"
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
    Expected (``T2``/``tau`` → the Lindblad ``T2_GS``; others ``—``) vs Calculated, plus R²."""
    from IPython.display import Markdown, display

    field = float(data["field"])
    expected = {"tau": f"{T2_GS:.{decimals}g}", "T2": f"{T2_GS:.{decimals}g}"}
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
    """Render the Ramsey field-inference table from :func:`plot_ramsey_field_sweep_result`'s
    ``summary``: per field the fringe (FFT and fit) and the field inferred from the exact
    fixed-drive relation ``B = 2π(f − f₀)/μₑ``, vs the applied field; plus the fringe-vs-B
    linear-fit slope as a consistency check against the parameter-free theory slope
    ``μₑ/2π`` (``slope_ratio ≈ 1``). With retracked-drive data (negative control) the
    inferred fields are meaningless by construction and the title says so."""
    from IPython.display import Markdown, display

    retracked = bool(summary.get("retrack_drive", True))
    rows = []
    for r in summary["per_field"]:
        lbl = f"{r['field']:.0f} G"
        rows.append((lbl, "fringe FFT (MHz)", "FFT-peak fringe", "—", _num(r.get("f_fft"))))
        rows.append((lbl, "fringe fit (MHz)", "best-fit fringe (detuning/2π)", "—",
                     _num(r.get("f_fit"))))
        rows.append((lbl, "B (G)", r"$B = 2\pi(f-f_0)/\mu_e$ (fixed drive)",
                     _num(r.get("B_expected")), _num(r.get("B_inferred"))))
    rows.append(("all", "slope (MHz/G)", "fringe-vs-B linear fit",
                 _num(summary.get("theory_slope")), _num(summary.get("slope"))))
    rows.append(("all", "slope ratio", r"fit slope / theory ($\mu_e/2\pi$); ≈1 confirms "
                 "the detuning relation", "1", _num(summary.get("slope_ratio"))))
    mode = " — retracked drive (negative control: B not recoverable)" if retracked else ""
    title = (f"Ramsey field inference{(' — ' + model_label) if model_label else ''}"
             f"{mode}")
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Field")))


def show_ramsey_comparison_table(summary: dict, decimals: int = 4) -> None:
    """Render the pairwise 0-vs-B Ramsey comparison (from
    :func:`plot_ramsey_field_comparison_result`) as a Markdown table instead of a bare print: the
    0-field and field fringes, their shift and the single-peak B, plus the full-spectrum-difference
    metrics (Δ-peak frequency, integrated |ΔF|)."""
    from IPython.display import Markdown, display

    field = summary.get("field", float("nan"))
    retracked = bool(summary.get("retrack_drive", True))
    b_meaning = (r"field from $2\pi\Delta f/\mu_e$ (retracked drive → expected ~0: "
                 "negative control)" if retracked
                 else r"field from $2\pi\Delta f/\mu_e$ (fixed drive)")
    rows = [
        ("fringe", "f0 (MHz)", "0-field FFT-peak fringe", "—", _num(summary.get("f_zero"))),
        ("fringe", "fB (MHz)", "field FFT-peak fringe", "—", _num(summary.get("f_field"))),
        ("fringe", "Δf (MHz)", "fringe shift fB−f0", "—", _num(summary.get("delta_f"))),
        ("fringe", "B (G)", b_meaning, _num(field), _num(summary.get("B_inferred"))),
        ("spectrum", "Δ-peak (MHz)", "freq of max |F(B)−F(0)|", "—",
         _num(summary.get("f_peakdiff"))),
        ("spectrum", "B (G, from Δ-peak)", r"field from $2\pi f_{\Delta\rm peak}/\mu_e$ "
         "(qualitative)", _num(field), _num(summary.get("B_from_peakdiff"))),
        ("spectrum", "∫|ΔF|", "integrated spectrum change (grows with B)", "—",
         _num(summary.get("area_diff"))),
    ]
    title = f"Ramsey 0-vs-B comparison — {summary.get('model', '')} (actual B={field:.0f} G)"
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Quantity")))


def show_spin_echo_field_table(summary: dict, model_label: str | None = None,
                               decimals: int = 4) -> None:
    """Render the spin-echo observables-vs-field table from
    :func:`plot_spin_echo_field_sweep_result`. The echo refocuses static detunings, so there
    is no fringe-based field inference here (see the README section "Analysis methods" and Tutorial 7); per field
    the table reports the winning fit, ``T2`` against the Lindblad ``T2_GS``, the stretch
    exponent ``p`` and — when the ESEEM candidate wins — the envelope-modulation frequency
    ``f_m`` and depth."""
    from IPython.display import Markdown, display

    rows = []
    for r in summary["per_field"]:
        lbl = f"{r['field']:.0f} G"
        rows.append((lbl, "best fit", "winning candidate (reduced $\\chi^2$)", "—",
                     str(r.get("best", "—"))))
        rows.append((lbl, r"$T_2$ ($\mu$s)", "echo decay time (Lindblad limit)",
                     f"{T2_GS:.{decimals}g}", _num(r.get("T2"))))
        rows.append((lbl, "p", "stretch exponent", "1", _num(r.get("p"))))
        rows.append((lbl, "$f_m$ (MHz)", "ESEEM modulation freq (nan = no modulation)",
                     "—", _num(r.get("f_mod"))))
        rows.append((lbl, "$|A_m/A|$", "ESEEM modulation depth", "—",
                     _num(r.get("mod_depth"))))
    title = (f"Spin echo vs field{(' — ' + model_label) if model_label else ''} "
             "(no fringe-based B inference: static detunings are refocused)")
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


_2PI_TAG_LABEL = {"current": "current convention", "2pi": "static H ×2π (what-if)"}


def show_odmr_2pi_table(summary: dict, decimals: int = 4) -> None:
    """Render the ODMR 2π-comparison dip summary (from
    :func:`plot_odmr_2pi_comparison_result`) as a Markdown table: per curve the detected
    local minima (MHz, true axis) against the expected dips ``f± (± A_par/2)``."""
    from IPython.display import Markdown, display

    expected = ", ".join(f"{x:.{decimals}g}" for x in summary["dips_expected"])
    rows = []
    for curve, mins in summary["minima"].items():
        proto, _, tag = curve.partition("_")
        found = ", ".join(f"{x:.{decimals}g}" for x in mins) if mins else "—"
        rows.append((f"{proto.upper()} — {_2PI_TAG_LABEL.get(tag, tag)}", "dips (MHz)",
                     "detected local minima on the true MHz axis", expected, found))
    title = (f"ODMR units-convention comparison — expected vs detected dips "
             f"(B={summary['field']:.0f} G)")
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Curve")))


def show_pl_2pi_table(contrast: dict, decimals: int = 4) -> None:
    """Render the readout-contrast half of the PL 2π comparison (the ``summary`` returned by
    :func:`plot_pl_2pi_comparison_result`) as a Markdown table: ``s0``, ``s1`` and the
    derived contrast per convention."""
    from IPython.display import Markdown, display

    rows = []
    for tag, c in contrast.items():
        lbl = _2PI_TAG_LABEL.get(tag, tag)
        rows.append((lbl, "s0", "bright (m_s=0) readout reference", "—",
                     f"{c['s0']:.{decimals}g}"))
        rows.append((lbl, "s1", "dark (π-pulsed) readout reference", "—",
                     f"{c['s1']:.{decimals}g}"))
        rows.append((lbl, "C", r"contrast $(s_0-s_1)/s_0$", "—", f"{c['C']:.{decimals}g}"))
    display(Markdown(fit_comparison_table_markdown(
        "Readout contrast — units-convention comparison", rows, first_col="Convention")))


def show_ramsey_2pi_table(data: dict, top_n: int = 1, decimals: int = 4) -> None:
    """Best-of-many Ramsey fits for both conventions of
    :func:`compute_ramsey_2pi_comparison`, rendered as the usual expected-vs-calculated
    Markdown table. Expected fringes come from the eigenvalue prediction — the observable
    ``δ/2π`` for the current convention and the physical ``δ`` (×2π) for the fixed model;
    decay times are expected at the Lindblad ``T2_GS`` in both."""
    from IPython.display import Markdown, display

    import core.plot_funcs as pf
    from core.protocols.analysis import expected_fringes
    from core.utils import stand

    from .plots import _ramsey_fit_candidates

    t = np.asarray(data["free_times"], dtype=float)
    freqs, _ = expected_fringes("Doherty", data["field"], data["drive"])
    f_pred = float(freqs[0]) if freqs.size else float("nan")
    rows = []
    for tag, factor in (("current", 1.0), ("2pi", 2 * np.pi)):
        y = stand(np.real(np.asarray(data["signals"][tag])))
        ranked = pf.best_fit(t, y, _ramsey_fit_candidates(t, y, "Doherty", data["field"],
                                                          data["drive"]))
        f_exp = f_pred * factor
        expected = {"f": f"{f_exp:.{decimals}g}", "f1": f"{f_exp:.{decimals}g}",
                    "f2": f"{f_exp:.{decimals}g}",
                    "T2s": f"{T2_GS:.{decimals}g}", "tau": f"{T2_GS:.{decimals}g}"}
        lbl = _2PI_TAG_LABEL[tag]
        for r in ranked[:top_n]:
            for p in r["param_names"]:
                rows.append((lbl, f"{r['name']}: {p}", _param_meaning(r["name"], p),
                             expected.get(p, "—"), _fmt_pair(r["params"][p])))
            rows.append((lbl, "$R^2$", "goodness of fit", "—", f"{r['r2']:.4f}"))
    title = (f"Ramsey units-convention comparison — best fits "
             f"(Doherty, B={data['field']:.0f} G)")
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Convention")))


def show_spin_echo_2pi_table(data: dict, top_n: int = 1, decimals: int = 4) -> None:
    """Best-of-many echo fits for both conventions of
    :func:`compute_spin_echo_2pi_comparison`, rendered as the usual Markdown table. The decay
    time is Lindblad-side, so ``T2`` is expected at ``T2_GS`` in *both* conventions (the null
    result); any fitted ESEEM ``f_m`` should scale ×2π between them."""
    from IPython.display import Markdown, display

    import core.plot_funcs as pf

    from .plots import _spin_echo_candidates

    t = np.asarray(data["echo_times"], dtype=float)
    expected = {"tau": f"{T2_GS:.{decimals}g}", "T2": f"{T2_GS:.{decimals}g}", "p": "1"}
    rows = []
    for tag in ("current", "2pi"):
        y = np.real(np.asarray(data["signals"][tag]))
        ranked = pf.best_fit(t, y, _spin_echo_candidates(t, y))
        lbl = _2PI_TAG_LABEL[tag]
        for r in ranked[:top_n]:
            for p in r["param_names"]:
                rows.append((lbl, f"{r['name']}: {p}", _param_meaning(r["name"], p),
                             expected.get(p, "—"), _fmt_pair(r["params"][p])))
            rows.append((lbl, "$R^2$", "goodness of fit", "—", f"{r['r2']:.4f}"))
    title = (f"Spin-echo units-convention comparison — best fits "
             f"(Doherty, B={data['field']:.0f} G; $T_2$ expected at the Lindblad limit "
             "in both)")
    display(Markdown(fit_comparison_table_markdown(title, rows, first_col="Convention")))


def show_benchmark_maps_table(data: dict) -> None:
    """Render the QuTiP map-backend timings (:func:`compute_benchmark_maps`) as a Markdown
    table: mean ± std per backend, speed-up vs ``serial_map``, and the platform (the winner
    is platform-dependent — fork vs spawn vs MPI setup)."""
    from IPython.display import Markdown, display

    serial = data["results"].get("serial_map", {})
    serial_mean = serial.get("mean")
    headers = ["Map backend", "Time (s)", "Speed-up vs serial_map"]
    lines = [f"**QuTiP map backends — platform: {data.get('platform_system', '?')}** "
             f"(`{data.get('platform', '?')}`)  ",
             f"model={data.get('model', '?')}, runs={data.get('runs', '?')}, "
             f"repeats={data.get('repeats', '?')}",
             "",
             "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for name in data["maps"]:
        r = data["results"].get(name, {})
        if "mean" in r:
            t = f"{r['mean']:.3f} ± {r['std']:.3f}"
            sp = f"{serial_mean / r['mean']:.2f}×" if serial_mean and r["mean"] else "—"
        else:
            t, sp = f"unavailable ({r.get('error', '?')})", "—"
        lines.append("| " + " | ".join([f"`{name}`", t, sp]) + " |")
    display(Markdown("\n".join(lines)))


def show_benchmark_table(data: dict) -> None:
    """Render the benchmark timings as a Markdown table (serial vs parallel mean ± std, and the
    parallel speed-up) instead of plain printed text, with the platform the timings were produced on.
    The serial/parallel ratio is OS-dependent (process spawn vs fork), so the platform is stated."""
    from IPython.display import Markdown, display

    system = data.get("platform_system", "unknown")
    plat = data.get("platform", "unknown")
    levels = {"no-HF": "7-level", "Doherty": "14-level", "Duarte": "14-level",
              "Magaletti": "14-level", "Doherty x2pi": "14-level"}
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

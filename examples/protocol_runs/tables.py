"""In-notebook eigenstate tables.

Renders the ``state_table`` from :func:`compute_energy_levels` as a Markdown/LaTeX table for quick
on-screen inspection, mirroring the column layout of the compiled ``Tables/*.tex`` files
(``B | E_1 | ... | E_n``) WITHOUT reading from or writing to ``Tables/``. GS and ES eigenstates are
laid out as ``E_1..E_n`` left to right (GS first, then ES), matching the dissertation tables.
"""

from __future__ import annotations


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

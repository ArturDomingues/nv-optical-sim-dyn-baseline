# NV Optical Simulation – Dynamics Baseline

This repository contains the baseline code for simulating the dynamics of nitrogen-vacancy (NV) centers in diamond under optical excitation. The simulation models the population dynamics of the NV center's electronic states, accounting for various transition rates.

## Organization

- `core/`: The simulation package.
  - `models/`: One module per model — `magaletti` (Model 1), `duarte` (Model 2, anisotropic hyperfine), `doherty` (Model 3, isotropic hyperfine), and `nohf` (the bare 7-level NV shared by Models 2 & 3). Each defines the Hamiltonian, Lindblad operators and `mesolve` driver, and its header docstring cites the paper the model implements.
  - `protocols/`: Measurement protocols — `odmr`, `coherence` (Ramsey / spin echo), `readout`, and `analysis` (expected fringe frequencies from the model eigenvalues and fringe ↔ field conversions; it owns the units-convention rule described below).
  - `plot_funcs/`: Plotting helpers split by theme — `levels`, `populations`, `spectra`, `signals`, `theme`.
  - `constants.toml` / `constants.py`: Centralized physical constants (TOML source + loader), replacing the previously hardcoded values.
  - `utils.py`: Utility functions and the fit-model catalogue, including the literature forms used by the Ramsey/echo analysis (`ramsey_decay`, `two_cos_decay`, `echo_decay`, `eseem_echo` — each docstring cites its source).
- `examples/`: A thin engine (`protocol_runs`) that runs each protocol sweep, caches results as `.npy` under `examples/RawData/`, and renders figures into `examples/Figures/`. The `Tutorial N - *.ipynb` notebooks call this engine.
- `tests/`: Fast synthetic tests (`uv run pytest`) — no heavy sweeps; they cover the fit round-trips, the eigenvalue fringe predictions, and the plotting/table wiring.
- `original_ref_notebooks/`: Contains reference Jupyter notebooks from the original implementation.
  - `NV_Model_Scipy.ipynb`: Notebook solving the NV center dynamics simulation using rate equations with SciPy (implementated by Prof. Dr. Sérgio Ricardo Muniz).
  - `NV_sims_qutip_proto.ipynb`: Prototyping (used to change some parameters and different regimes during development) notebook for solving the NV center dynamics using QuTiP (Quantum Toolbox in Python). This is the latest implementation and used in some of the final results.
  - `NV_sims_qutip.ipynb`: First implementation notebook for solving the NV center dynamics using QuTiP, incorporate the refinements and optimizations from proto, but was the one used for calculating ODMR, Ramsey and B x PL plot with varying angle.
  - `plots.ipynb`: Notebook containing various plots generated from the simulation results, used for refining the visual of the plots and also have some SNR plots.
- `Tutorial N - *.ipynb`: Tutorial notebooks that guide the user through the simulation process, explaining how to set up and run simulations in different situations; the leading number gives the recommended reading order and `*` names the situation being simulated (1 Energy Levels, 2 Benchmark, 3 Populations, 4 Photoluminescence, 5 ODMR, 6 Ramsey, 7 Spin Echo). The energy-level structure comes first, then the benchmark (so the parallel/serial choice is made early), then the dynamics tutorials in the dissertation's presentation order.
- Reference papers (PDF) are kept at the repository root **locally only** — they are copyrighted and git-ignored. Full citations live in the module docstrings and in the tutorials. What is used where:
  - **NV models and optical-cycle rates** (`core/models/`, `core/constants.toml` `[rates]`; Tutorials 1–5): [Doherty et al., *Phys. Rep.* **528**, 1 (2013)](https://doi.org/10.1016/j.physrep.2013.02.001) (model 1), [Duarte et al., *Phys. Rev. B* **103**, 195443 (2021)](https://doi.org/10.1103/PhysRevB.103.195443) (model 2 and rate rows 1–4), [Magaletti et al., arXiv:2309.06203 (2023)](https://arxiv.org/abs/2309.06203) (model 3), and [Zadeh-Haghighi et al., arXiv:2407.05569 (2024)](https://arxiv.org/abs/2407.05569) (rate row 0, from their 8-level model with both singlet states; those rates trace back to [Dumeige et al., *Phys. Rev. B* **87**, 155202 (2013)](https://doi.org/10.1103/PhysRevB.87.155202) and [Tetienne et al., *New J. Phys.* **14**, 103033 (2012)](https://doi.org/10.1088/1367-2630/14/10/103033)). [Ernst et al., arXiv:2304.02521 (2023)](https://arxiv.org/abs/2304.02521) informs the excited-state discussion, and [Barry et al., *Rev. Mod. Phys.* **92**, 015004 (2020)](https://journals.aps.org/rmp/abstract/10.1103/RevModPhys.92.015004) is the general NV-magnetometry reference.
  - **Ramsey and spin-echo analysis** (`core/utils.py` fit catalogue, `core/protocols/analysis.py`; Tutorials 6–7): [Ramsey, *Phys. Rev.* **78**, 695 (1950)](https://journals.aps.org/pr/abstract/10.1103/PhysRev.78.695), [Hahn, *Phys. Rev.* **80**, 580 (1950)](https://journals.aps.org/pr/abstract/10.1103/PhysRev.80.580), [Rowan, Hahn & Mims, *Phys. Rev.* **137**, A61 (1965)](https://journals.aps.org/pr/abstract/10.1103/PhysRev.137.A61), [Krantz et al., *Appl. Phys. Rev.* **6**, 021318 (2019)](https://pubs.aip.org/aip/apr/article/6/2/021318/570326/A-quantum-engineer-s-guide-to-superconducting), and Barry et al. (2020) above; each fit-model docstring cites its specific source.
  - The author's master's dissertation (PDF at the root, local only) is the primary source for the conventions and parameter choices reproduced by this baseline.
- `core-old/`, `Figs/`, `Figs-Dissert/`, `Tables/`, `ArraysColab/`, `First attempt of Tutorials/` and `original_ref_notebooks/`: historical material kept for provenance/history tracking; intentionally unpolished and read-only.

## Units convention (read before interpreting time-domain results)

Frequencies and rates are in **MHz**, times in **µs**, magnetic fields in **G** (`core/constants.toml`). One deliberate, documented convention must be kept in mind: the model Hamiltonians feed these linear-frequency constants directly into QuTiP, whose solvers interpret Hamiltonian entries as **angular** frequencies (rad/µs). Resonance conditions are unaffected (drive and level splittings share the convention, so ODMR dip positions and energy-level plots are exact), and the Lindblad rates are genuine linear rates (µs⁻¹). But **free-precession phases evolve a factor 2π slower than physical**: a drive–transition detuning of δ (in constant units) appears in a simulated time-domain signal at **δ/2π MHz**. Verified numerically: a fixed-drive Ramsey run at B = 1 G (detuning μₑB = 2.8 MHz) fringes at 0.446 MHz = 2.8/2π.

This baseline keeps the convention for reproducibility of the dissertation results rather than rescaling the Hamiltonians. All analysis code converts through `core.protocols.analysis` (`expected_fringes`, `field_from_fringe` — e.g. `B = 2π·Δf_fringe/μₑ`); decay constants need no conversion. Tutorials 6–7 state this wherever it matters.

## Performance / parallelism

Protocol sweeps map their points through one of QuTiP's interchangeable map backends: `serial_map` (plain loop), `parallel_map` (multiprocessing), `loky_pmap` (loky worker pool — the default and the dissertation's choice) or `mpi_pmap` (MPI, needs the optional `mpi4py`). Which backend is fastest is strongly platform-dependent (Linux *forks* worker processes cheaply; Windows *spawns* them expensively; MPI depends on the environment). The sweep-heavy tutorials expose a `PMAP` switch in their setup cell and every sweep function accepts `pmap="<backend>"`. **Run Tutorial 2 (Benchmark), especially its map-backend section, on your machine first** and set `PMAP` to the winner — that hour can save several hours in the ODMR, Ramsey and spin-echo tutorials.

Each tutorial also carries a small **units-convention appendix** (Doherty model, shipped convention vs a what-if with the static Hamiltonian ×2π) demonstrating per protocol what the convention does and does not affect; Tutorial 5's Appendix B is the anchor experiment and Tutorial 1's shows the exact frequency-domain invariance.

## Analysis methods (Ramsey / spin echo)

- **Ramsey (Tutorial 6):** the fringe oscillates at the drive–transition **detuning** (Ramsey 1950; Krantz et al. 2019, Eq. (44)). Fits (`core/utils.py`): `ramsey_decay` = `A + B·e^(−τ/T₂*)·cos(2πfτ+φ)` and the two-line FID `two_cos_decay` under a stretched envelope (Barry et al. 2020, Sec. I.E). Expected fringes come from diagonalizing the model's ground-state Hamiltonian (`core/protocols/analysis.py::expected_fringes`); with the drive retracked to resonance it sits at the **center of the ¹⁵N doublet**, so the hyperfine fringe is the **A∥/2** detuning (≈ 1.5 MHz, observable at A∥/4π under the units convention above), not A∥. Field inference uses **fixed-drive** runs (`retrack_drive=False`), where B follows exactly from the fringe (`field_from_fringe`, B = 2πΔf/μₑ); the retracked-drive fringe is field-independent and is shown as a negative control.
- **Spin echo (Tutorial 7):** the central π pulse refocuses static detunings (Hahn 1950); the envelope is fit with `echo_decay` = `A + B·e^(−(t/T₂)^p)` and the ESEEM-modulated `eseem_echo` (Rowan, Hahn & Mims 1965 — echo-envelope modulation lives at nuclear-transition frequencies, so no magnetic field can be read from a fringe slope). Because the models dephase through Markovian Lindblad operators (white noise), the echo T₂ equals the Lindblad T₂ — the experimental T₂ ≫ T₂* extension requires slow bath noise that a time-independent Lindblad model does not contain, and the tutorial says so explicitly.

## Data

The pre-computed simulation data is **published on Zenodo**, not in this repository (the raw arrays are large). The Zenodo archive contains:

- `examples/RawData/` — the per-protocol result caches (`.npy`) the tutorials load;
- `ArraysColab/` — the large Monte-Carlo / hyperfine result arrays used by `plots.ipynb`.

To run the tutorials without re-simulating, download the archive and extract `examples/RawData/` back into this repository (preserving the `example_<name>/<name>.npy` layout). The notebooks then load the caches directly. Each `Tutorial N - *.ipynb` has a `RECOMPUTE` flag at the top: with `RECOMPUTE = False` (default) it loads a cache if present and otherwise recomputes that result; set `RECOMPUTE = True` to force recomputation, or run `examples/_generate_caches.py` to regenerate everything. Some sweeps (notably the Ramsey field/Rabi grid and the photoluminescence-vs-field scan) are computationally demanding. Notebooks resolve the repository root automatically, so they run from any working directory.

### How the published data was produced

The caches in the Zenodo archive were generated by running the tutorials headlessly (Linux, `PMAP = "parallel_map"`, `NUM_CPUS = 6` — the Tutorial 2 benchmark winner on the production machine), in two passes. Pass 1 recomputes everything and writes the caches (`RECOMPUTE = True`, the state the notebooks were in):

```bash
for nb in Tutorial\ {1..7}*.ipynb; do
  echo "=== $nb ==="
  uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 "$nb" || break
done
```

Then the `RECOMPUTE` flag is flipped to `False` in each notebook's setup cell, so the shipped notebooks load the caches. Pass 2 re-executes from the caches to render one HTML report per tutorial, then strips the notebook outputs (the shipped notebooks are output-free; the HTML files are the record of the run):

```bash
for nb in Tutorial\ {1..7}*.ipynb; do
  echo "=== $nb ==="
  uv run jupyter nbconvert --to html --execute \
    --ExecutePreprocessor.timeout=-1 "$nb" || break
  uv run jupyter nbconvert --clear-output --inplace "$nb"
done
```

The original reference notebook `plots.ipynb` is kept as a development artifact and is *not* wired to the cache system: running it requires first running `NV_sims_qutip.ipynb` fully with the various Rabi-frequency values to generate the data files it expects (the required values are encoded in the file names it loads).

## AI Use Disclaimer

Parts of this repository — in particular the reorganization of `core/` into a package, the `examples/` engine, and portions of the tutorial notebooks and documentation — were developed with the assistance of AI coding tools (Anthropic's Claude / Claude Code). The work was author-directed: the AI was used to refactor, package, and document existing physics and to assemble protocol runs, with every change reviewed and validated by the author against the reference notebooks (`original_ref_notebooks/`) and the master's dissertation cited below.

Scope of validation: the **ODMR**, **photoluminescence**, **population dynamics**, and **energy-level** results reproduce those in the dissertation (with parameters noted in the respective tutorials). The **Ramsey** and **Hahn (spin) echo** tutorials are **additions not present in the dissertation** — Ramsey was being computed as the dissertation was finalized and is included here; the Hahn-echo run was assembled afterwards with AI assistance to provide a complete set of the most-used NV protocols. The underlying models and physics in all cases are the author's; the AI assistance was for code structure, plotting/fitting helpers, and tutorial wiring.

The Ramsey/spin-echo **analysis** (fit forms, expected-fringe predictions, field inference, and the units-convention documentation above) was subsequently corrected and grounded in the literature with AI assistance (Claude Code): the fits were replaced with the standard forms from Barry et al. (2020) / Krantz et al. (2019) / Rowan–Hahn–Mims (1965), the expected fringe frequencies are now derived from the model Hamiltonians instead of assumed, and the numerical verification against the shipped caches (e.g. the 0.446 MHz = μₑ·1G/2π fringe) was carried out as part of that work. All physics decisions were reviewed and approved by the author.

## Additional Information

- [QuTiP Documentation](http://qutip.org/docs/latest/index.html): Official documentation for the QuTiP library, which is used for quantum dynamics simulations in this project.
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/): Official documentation for the SciPy library, which provides tools for scientific computing in Python.
- [My Master Dissertation](https://www.teses.usp.br/teses/disponiveis/76/76134/tde-25112025-095217): My master dissertation that includes detailed explanations of the models, methods, and results related to NV center dynamics simulations.
- [Zenodo Repository](https://zenodo.org/): Repository containing datasets and additional resources related to the NV center dynamics simulations(For now, this is a placeholder link).
- [QuaCCAToo](https://github.com/QISS-HZB/QuaCCAToo): Python library for simulating and analyzing spin dynamics of color centers for quantum technology applications. The place where this project is planned to be integrated in the future.

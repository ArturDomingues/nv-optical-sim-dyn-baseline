# NV Optical Simulation – Dynamics Baseline

This repository contains the baseline code for simulating the dynamics of nitrogen-vacancy (NV) centers in diamond under optical excitation. The simulation models the population dynamics of the NV center's electronic states, accounting for various transition rates.

## Organization

- `core/`: The simulation package.
  - `models/`: One module per model — `magaletti` (Model 1), `duarte` (Model 2, anisotropic hyperfine), `doherty` (Model 3, isotropic hyperfine), and `nohf` (the bare 7-level NV shared by Models 2 & 3). Each defines the Hamiltonian, Lindblad operators and `mesolve` driver.
  - `protocols/`: Measurement protocols — `odmr`, `coherence` (Ramsey / spin echo), and `readout`.
  - `plot_funcs/`: Plotting helpers split by theme — `levels`, `populations`, `spectra`, `signals`, `theme`.
  - `constants.toml` / `constants.py`: Centralized physical constants (TOML source + loader), replacing the previously hardcoded values.
  - `utils.py`: Utility functions for data handling and processing.
- `examples/`: A thin engine (`protocol_runs`) that runs each protocol sweep, caches results as `.npy` under `examples/RawData/`, and renders figures into `examples/Figures/`. The `Tutorial N - *.ipynb` notebooks call this engine.
- `original_ref_notebooks/`: Contains reference Jupyter notebooks from the original implementation.
  - `NV_Model_Scipy.ipynb`: Notebook solving the NV center dynamics simulation using rate equations with SciPy (implementated by Prof. Dr. Sérgio Ricardo Muniz).
  - `NV_sims_qutip_proto.ipynb`: Prototyping (used to change some parameters and different regimes during development) notebook for solving the NV center dynamics using QuTiP (Quantum Toolbox in Python). This is the latest implementation and used in some of the final results.
  - `NV_sims_qutip.ipynb`: First implementation notebook for solving the NV center dynamics using QuTiP, incorporate the refinements and optimizations from proto, but was the one used for calculating ODMR, Ramsey and B x PL plot with varying angle.
  - `plots.ipynb`: Notebook containing various plots generated from the simulation results, used for refining the visual of the plots and also have some SNR plots.
- `Tutorial N - *.ipynb`: Tutorial notebooks that guide the user through the simulation process, explaining how to set up and run simulations in different situations; the leading number gives the recommended reading order and `*` names the situation being simulated (1 Populations, 2 Photoluminescence, 3 Energy Levels, 4 Benchmark, 5 ODMR, 6 Ramsey, 7 Spin Echo).

## Data

The pre-computed simulation data is **published on Zenodo**, not in this repository (the raw
arrays are large). The Zenodo archive contains:

- `examples/RawData/` — the per-protocol result caches (`.npy`) the tutorials load;
- `ArraysColab/` — the large Monte-Carlo / hyperfine result arrays used by `plots.ipynb`.

To run the tutorials without re-simulating, download the archive and extract `examples/RawData/`
back into this repository (preserving the `example_<name>/<name>.npy` layout). The notebooks then
load the caches directly. Each `Tutorial N - *.ipynb` has a `RECOMPUTE` flag at the top: with
`RECOMPUTE = False` (default) it loads a cache if present and otherwise recomputes that result;
set `RECOMPUTE = True` to force recomputation, or run `examples/_generate_caches.py` to regenerate
everything. Some sweeps (notably the Ramsey field/Rabi grid and the photoluminescence-vs-field
scan) are computationally demanding. Notebooks resolve the repository root automatically, so they
run from any working directory.

The original reference notebook `plots.ipynb` is kept as a development artifact and is *not* wired
to the cache system: running it requires first running `NV_sims_qutip.ipynb` fully with the various
Rabi-frequency values to generate the data files it expects (the required values are encoded in the
file names it loads).

## AI Use Disclaimer

Parts of this repository — in particular the reorganization of `core/` into a package, the `examples/` engine, and portions of the tutorial notebooks and documentation — were developed with the assistance of AI coding tools (Anthropic's Claude / Claude Code). The work was author-directed: the AI was used to refactor, package, and document existing physics and to assemble protocol runs, with every change reviewed and validated by the author against the reference notebooks (`original_ref_notebooks/`) and the master's dissertation cited below.

Scope of validation: the **ODMR**, **photoluminescence**, **population dynamics**, and **energy-level** results reproduce those in the dissertation (with parameters noted in the respective tutorials). The **Ramsey** and **Hahn (spin) echo** tutorials are **additions not present in the dissertation** — Ramsey was being computed as the dissertation was finalized and is included here; the Hahn-echo run was assembled afterwards with AI assistance to provide a complete set of the most-used NV protocols. The underlying models and physics in all cases are the author's; the AI assistance was for code structure, plotting/fitting helpers, and tutorial wiring.

## Additional Information

- [QuTiP Documentation](http://qutip.org/docs/latest/index.html): Official documentation for the QuTiP library, which is used for quantum dynamics simulations in this project.
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/): Official documentation for the SciPy library, which provides tools for scientific computing in Python.
- [My Master Dissertation](https://www.teses.usp.br/teses/disponiveis/76/76134/tde-25112025-095217): My master dissertation that includes detailed explanations of the models, methods, and results related to NV center dynamics simulations.
- [Zenodo Repository](https://zenodo.org/): Repository containing datasets and additional resources related to the NV center dynamics simulations(For now, this is a placeholder link).
- [QuaCCAToo](https://github.com/QISS-HZB/QuaCCAToo): Python library for simulating and analyzing spin dynamics of color centers for quantum technology applications. The place where this project is planned to be integrated in the future.

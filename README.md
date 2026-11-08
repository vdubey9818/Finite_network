# Evolutionary Games on Finite Networks

Python code for studying evolutionary stability, invasion resistance, replacement resistance, drift and diffusion, and fixation probabilities in finite populations on networks. The scripts are organized by main and supplementary figure number.

The examples include two-strategy coordination and anti-coordination games, Harmony, Prisoner's Dilemma, Snowdrift, and three-strategy games including Rock-Paper-Scissors (RPS), Hawk-Dove-Bourgeois (HDB) game, etc.

## Repository structure

| Folder | Contents |
| --- | --- |
| `Fig. 2/` | Three-strategy stability diagrams for RSP, HDB, and coordination games. |
| `Fig. 3/` | Two-strategy coordination and anti-coordination analyses, including strategy-specific ESS_N,k. |
| `Supplementary/Fig. 1/` | Two-strategy birth-death simulations and comparisons of estimated and theoretical drift and diffusion. |
| `Supplementary/Fig. 2/` | Three-strategy RPS birth-death simulations and drift/diffusion comparisons. |
| `Supplementary/Fig. 3/` | Two-strategy fixation simulations and comparison plots. |
| `Supplementary/Fig. 4/` | Three-strategy RPS fixation simulations and comparison plots. |
| `Supplementary/Fig. 5/` | Additional three-strategy ESS_N,k condition diagrams with all the critical degrees |

Some folders also contain saved simulation data (`.npz`) and generated figures (`.png`).

## Requirements

The scripts use Python 3 and these third-party packages:

- NumPy
- SciPy
- Matplotlib
- NetworkX

Install them on Windows using:

```powershell
py -m pip install numpy scipy matplotlib networkx
```

If your Python installation uses `python` instead of `py`, substitute `python` in the commands below. Exact Python and package versions have not been pinned in this repository.

## Running the code

Run each script **from its own folder**. Data and figure paths are generally relative to the current working directory. The examples below assume your terminal starts in the repository root; return to that root before starting a different example.

Parameters are edited directly in the scripts. There is no single command that regenerates all figures.

### Main Figure 2: three-strategy stability diagrams

For the RSP example:

```powershell
cd "Fig. 2\RPS_game"
py ESS_Nk_combined.py
py Inv_Rep_conditions_combined.py
```

The HDB and three-strategy coordination folders contain scripts with the same names. These scripts calculate conditions and save figures without loading simulation trajectory files.

### Main Figure 3: two-strategy resistance diagrams

```powershell
cd "Fig. 3\2by2_coordination_games"
py Inv_Rep_combined.py
```

The anti-coordination folder provides a corresponding script. Within each game's strategy folders, `invasion_resistance.py` evaluates invasion resistance and `fixation_N_Vs_k.py` evaluates fixation-based replacement resistance across population size and network degree.

### Supplementary Figure 1: two-strategy drift and diffusion

Each game folder contains:

1. `birth_death_process_data.py`: generates `BD_process_runs_data.npz`.
2. `estimate_drift_difussion.py`: loads that data and saves a comparison figure.

If the data file is already present, the plotting/estimation step can be run directly. For example:

```powershell
cd "Supplementary\Fig. 1\Harmony_game"
py estimate_drift_difussion.py
```

**Windows regeneration note:** These scripts have been run successfully on Ubuntu. Windows compatibility has not been verified. Some multiprocessing scripts may require adjustments before regenerating simulation data on Windows.

### Supplementary Figure 2: three-strategy drift and diffusion

```powershell
cd "Supplementary\Fig. 2\RPS_game"
py birth_death_process_data_3by3.py
py estimate_drift_difussion.py
```

The generator writes trajectory chunks to `BD_process_runs_data/runs_*.npz`. The estimation script reads those chunks and produces drift and diffusion comparison plots. Skip generation if the required chunks are already available.

### Supplementary Figure 3: two-strategy fixation probabilities

Each game folder contains `fixation_parallel.py` for simulation and `ploting.py` for plotting. For example:

```powershell
cd "Supplementary\Fig. 3\Harmony_game"
py fixation_parallel.py
```

Before running `py ploting.py`, update its `filename` to match the generated `.npz` file and check that its theoretical parameters match the simulation.

### Supplementary Figure 4: three-strategy fixation probabilities

```powershell
cd "Supplementary\Fig. 4\RPS_game"
py fixation_rps_game.py
py plotting.py
```

The simulation saves a parameter-dependent `.npz` file. If simulation parameters are changed, update the input filename in `plotting.py` accordingly.

### Supplementary Figure 5: additional condition diagrams

```powershell
cd "Supplementary\Fig. 5\RPS_game"
py Inv_Rep_conditions_combined.py
```

Corresponding scripts are available in the HDB and coordination game folders.

## Parameters and reproducibility

- `N`: population size.
- `k`: degree of the regular network; the analytical expressions include terms involving `k - 2`, so use the model's intended domain `k > 2`.
- `A` or `A1`, `A2`, `A3`: payoff matrices.
- `omega`: selection strength.
- Other script-specific settings include `mu`, `gamma`, initial strategy frequencies, simulation time steps, trial counts, and random seeds.

Keep the payoff matrix and model parameters consistent between a simulation and the script used to compare it with theory. Existing images can represent parameter settings different from the current script defaults; reproducing a particular image requires matching its settings.

Some simulations use thousands of realizations and large trajectory arrays. Several birth-death scripts request 25 or 30 worker processes by default. Adjust `num_workers` to suit your computer; smaller trial counts are useful for a preliminary check but change statistical precision.

Run multiprocessing scripts as standalone `.py` files from a terminal. Saved outputs may be overwritten when a script is rerun with the same output filename. Stochastic results can vary unless random seeds and settings are controlled.

## Repository link

https://github.com/vdubey9818/Finite_network


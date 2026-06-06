# Stability in Competitive Search with Results Diversification

This repository contains simulation and analytical notebooks for studying diversity-aware ranking mechanisms in competitive search settings.

The main workflow in this project is organized around these notebooks:

- `uir_xquad_diverse.ipynb`
- `find_deviations_xmmr.ipynb`
- `utility_score_pairs.ipynb`
- `simulations_convergence.ipynb`


## Project Structure

- `uir_xquad_diverse.ipynb`: Sampling random games under the UIR-xQuAD ranking function, finding the unique equilibrium in each game and calculating the minimum and maximum pairwise distances between publishers documents.
- `find_deviations_xmmr.ipynb`: Analyzes score and utility deviations under xMMR, including equal-utility points and a boundary-case best response study. Used the demonstrate the lack of an equilibrium in the specified instance of the xMMR game.
- `utility_score_pairs.ipynb`: Searches for nontrivial pairs `(x, y)` with equal second-place utility and score under the specified instance of the xMMR game.
- `simulations_convergence.ipynb`: Runs convergence experiments using learning dynamics simulations for both UIR-xQuAD and UIR-xMMR, demonstrating an 100% convergence rate for both.

- `figures/`: Generated plots from notebook analyses.
- `environment.yml`: Conda environment definition.


## Notebook Guide

### 1) `uir_xquad_diverse.ipynb`

Purpose:
- Sample random UIR-xQuAD games, find the unique equilibrium in each sampled game, and measure how far publishers' strategies are from each other.

What it does:
- Sweeps over:
	- Number of publishers `n`
	- Aspect dimension `k`
	- Support size

- For each setting, samples random aspect distributions and computes equilibrium strategies.
- Measures pairwise publisher-document distances and records:
	- Minimum pairwise strategy distance
	- Maximum pairwise strategy distance
	- Frequency of zero-distance outcomes (diversity checks)

Key outputs:
- In-memory arrays `min_dists` and `max_dists`
- Printed zero-distance counts and ratios

### 2) `find_deviations_xmmr.ipynb`

Purpose:
- Demonstrate the lack of equilibrium in the specified xMMR instance by comparing score and utility incentives.

What it does:
- Defines score and utility functions based on parameters `a1`, `a2`, and `ae`.
- Samples both functions densely on `[0, 1]`.
- Detects local/global maxima and visualizes both curves together.
- Solves for points where utility equals its value at zero.
- Evaluates a boundary case with `x2 = 1` and computes player 3's best response numerically.

Key outputs:
- Figure: `figures/score_utility_functions_xmmr.png`
- Printed roots and best-response diagnostics

### 3) `utility_score_pairs.ipynb`

Purpose:
- Find and verify nontrivial pairs `(x, y)` with equal second-place utility and equal second-place score in the specified xMMR instance.

What it does:
- Defines two target functions from the same anchor parameters.
- Performs dense grid screening for candidate pairs.
- Refines candidates with `scipy.optimize.fsolve`.
- Verifies solution quality numerically.
- Classifies solutions into:
	- Regular: satisfy `x + y = a1 + a2`
	- Other: all remaining valid pairs
- Produces a visualization for diagnostics.

Key outputs:
- Printed counts of regular/other valid solution pairs
- Figure saved under `figures/`

### 4) `simulations_convergence.ipynb`

Purpose:
- Run learning dynamics simulations to empirically confirm convergence properties of UIR-xQuAD and UIR-xMMR.

What it does:
- Executes simulation sweeps across game settings.
- Aggregates convergence outcomes for both ranking mechanisms.
- Summarizes convergence ratio statistics from the generated results.

Key outputs:
- Reported convergence ratios for `UIRxQuAD` and `UIRxMMR`
- Empirical confirmation of 100% convergence in the documented experiment setup


## Reproducibility Notes

- `uir_xquad_diverse.ipynb` sets a fixed random seed (`np.random.seed(42)`) for reproducible sweeps.
- Notebook runtime may be substantial for dense sweeps and high sample counts.
- Generated figures are written to `figures/`; make sure this directory is writable.


## Experimental Infrastructure

The experiments were conducted on a laptop with an AMD Ryzen 7 5700U processor (8 cores, 16 threads), a base clock of 1.80 GHz, and integrated AMD Radeon Graphics. The hardware includes 16.0 GB RAM (13.9 GB usable) and CPU cache of 4 MB L2 / 8 MB L3. The software environment used Windows 11 Home (Version 25H2, OS Build 26200.8037) on a 64-bit architecture.


## License

See `LICENSE`.

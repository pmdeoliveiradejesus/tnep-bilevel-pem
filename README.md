# PEM in market-based bilevel transmission expansion planning

Code and data for the paper *Point estimate methods for market-based bilevel transmission expansion planning under wind uncertainty: admissibility, placement bias and exact plan selection* (P. M. De Oliveira-De Jesus, T. Castro Roa, W. D. Velásquez Barón, C. F. Díaz Vargas, M. A. Ríos Mesías), submitted to *Electric Power Systems Research*.

The model is the bilevel TEP of Garcés, Conejo, García-Bertrand and Romero (IEEE Trans. Power Syst., 2009), reformulated as an MPEC (strong duality, big-M) and as its single-level equivalent. The generation of two buses in each system is replaced by wind power with the same mean (Garver: buses 3 and 6; RTS-24: buses 7 and 16), and wind uncertainty is represented by Hong's 2m and 2m+1 point estimate schemes, Hong's schemes in the normal space, Gauss-Hermite quadrature, scenario reduction or Monte Carlo scenario sets. Every plan is then evaluated exactly over the discrete wind distribution (2523 market clearings in Garver, 1323 in the RTS-24).

## Contents

| Folder | Content |
|---|---|
| `code/` | Bilevel model of Garcés et al. (2009) in Pyomo (`tnep_bilevel.py`): MPEC mode (`mpec`) and single-level mode (`single`); data reader (`bilevel_data.py`); builder of the data workbooks (`build_data.py`). |
| `data/` | Network, offer and bid data of Garcés et al. (2009) for Garver's system and the IEEE RTS-24; wind duration data of Heydari & Barforoushi (2024). |
| `data/uncertainty/` | Wind moments, empirical distribution, and PEM concentration points and weights used in the paper. |
| `pem/` | Uncertainty model, Hong's schemes, Gauss-Hermite and scenario reduction (`uncertainty.py`), fast exact evaluation (`fast_eval.py`), local search (`local_search.py`), market scenarios (`cases.py`), one case of the paper (`bilevel_row.py`), batch runs (`run_all.py`), data export (`export_data.py`) and tables and figure of the results (`results_tables.py`). |
| `results/` | Raw results (`.json`, `.csv`, logs) of the main runs (`*_main_*`, folder `main/`), the sensitivity analysis (`*_sens_*`, `sens/`; `zp` = zero-price wind), the first revision (`*_rev_*`, `rev/`: exact moments, Gauss-Hermite, more Monte Carlo runs, local search, exact optima) and the second revision (`*_rev2_*`, `rev2/`: normal-space Hong, scenario reduction, `voll10` = load shedding at 10x the bid, `lsdet` = local search from the deterministic plan, more Monte Carlo runs), plus a few preliminary runs that enter the reference of best plans. `localsearch_*.json` hold the exact objective and expected energy not served of every plan evaluated. |

## Requirements

Python 3.10+ (results obtained with Python 3.14, Pyomo 6.11 and Gurobi 13.0.2 on a Dell i7-7700, 32 GB, Windows 11).

```bash
pip install -r requirements.txt
```

Gurobi with an academic licence is recommended; HiGHS can be used with `--solver highs` (or `PEM_SOLVER=highs` for `run_all.py`) for Garver's system.

## Reproducing the results

```bash
python code/build_data.py              # writes data/*.xlsx from the published tables
cd pem
python uncertainty.py                  # moments and admissibility (A1, A2) of Hong's schemes
python export_data.py                  # writes data/uncertainty/*.csv
python bilevel_row.py --case garver --r 0 --base-only   # deterministic case: bilevel row of Garcés, Table IV
python run_all.py                      # all main cases (about 25 h)
python run_all.py --sensitivity        # sensitivity analysis (about 18 h)
python results_tables.py               # decision-quality table and regret figure from results/
```

On Windows, `run_all.bat` and `run_sensitivity.bat` run the same scripts with a double click; on macOS, `run_all.command`. The batch runs can be resumed after an interruption. `python bilevel_row.py -h` lists the options of a single case.

## Revision (v2.0)

Changes after an internal peer review:

- **Exact moments of the decorrelated variables.** The approximation of Morales et al. (2010) / Cepeda & Ríos (2021) for the skewness and kurtosis of x = L⁻¹ξ (v1.x, "C1") is exact only for independent components and gives non-realizable moments for |r| = 0.75 (λ4 − λ3² < 1). `hong(..., moments="exact")` (now the default; `--moments c1` reproduces v1.x) computes them from the reference joint distribution.
- **Gauss–Hermite quadrature** (`gauss_hermite`, 3×3 and 5×5): tensor rule in the normal space of the copula, mapped through the inverse marginal CDF; admissible by construction and with off-axis points.
- **Fast exact evaluation** (`fast_eval.py`): one LP per market clearing with HiGHS (SciPy), identical to the Pyomo LP to 1e-6 relative and about 10 times faster; it also reports the expected energy not served (ENS).
- **Local search** (`local_search.py`): add / remove / move one circuit around the best plans found, scored with the exact evaluation.
- More Monte Carlo replications (30 for N = 5, 10 in both systems and N = 25 in Garver; 20 for N = 25 in the RTS-24) and exact optima of Garver for r = ±0.5.

```bash
cd pem
python run_all.py --revision --list    # 46 steps
python run_all.py --revision           # about 20-25 h; can be resumed (Windows: run_revision.bat)
```

Results go to `results/` (`*_rev_*`) and the log to `results/rev/run.log`. The local search reads all the plans in `results/`, including those of v1.x, so keep the folder complete.

## Second revision (v2.1)

- `hong_normal`: Hong's 2m and 2m+1 schemes in the independent standard-normal space of the copula (Nataf-type), admissible by construction.
- `reduce_joint`: fast forward scenario reduction (Heitsch & Römisch, 2003) of the reference joint distribution to k = 5, 9, 25 points.
- `--shed-mult`: load-shedding price as a multiple of the bid of the first block (default 100; sensitivity 10).
- `python run_all.py --revision2` (Windows: `run_revision2.bat`): 63 steps (includes the ablation "deterministic plan + local search"), about 30 h, resumable; the last step (exact RTS-24 optimum, r = -0.5, 12 h limit) can be stopped without losing the rest.

On Windows, the `.bat` files look for an Anaconda or Miniconda Python with Pyomo; if double-clicking fails, run the same command from Anaconda Prompt, e.g. `cd pem` and `python run_all.py --revision2`. A complete repetition of the first revision on the same computer gave identical plans in all 420 runs.

## Third revision (v2.2)

`python run_all.py --revision3` (Windows: `run_revision3.bat` or Anaconda Prompt): 30 steps, about 15 h (all 30 completed). `--swap` reverses the Cholesky ordering of Hong's sets; lower shedding price in the remaining 7 cases; exact optima of Garver for r = -0.75, +0.75 and zero prices; 6-h run of the exact RTS-24 problem (r = -0.5; incumbent = reference plan, gap about 25%). Results: `results/*_rev3_*`.

## Result files

Each `results/bilevel_<case>_r<correlation>_<tag>_<step>.json` contains one row per plan (`rows`: method, number of market clearings, plan, investment, in-sample objective, solver status, time, admissibility of the PEM set, exact objective and regret) and the exact evaluation of every plan (`evaluation`). Objectives are in M€/year.

## Data sources

- L. P. Garcés, A. J. Conejo, R. García-Bertrand, R. Romero, "A bilevel approach to transmission expansion planning within a market environment," IEEE Trans. Power Syst., 24(3), 2009.
- M. Heydari, T. Barforoushi (2024), wind data for Garver's system, Electric Power Systems Research 229:110182.
- J. C. Cepeda, M. A. Ríos (2021), moments of a 200 MW wind power plant on the IEEE RTS-24.

## Licence

MIT (see `LICENSE`). If you use this code, please cite the paper and the Zenodo archive (see `CITATION.cff`).

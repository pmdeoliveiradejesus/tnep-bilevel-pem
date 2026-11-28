# PEM in market-based bilevel transmission expansion planning

Code and data for the paper *Point estimate methods in market-based bilevel transmission expansion planning: admissibility conditions and decision quality* (P. M. De Oliveira-De Jesus, T. Castro Roa, W. D. Velásquez Barón, C. F. Díaz Vargas, M. A. Ríos Mesías), submitted to *Electric Power Systems Research*.

The model is the bilevel TEP of Garcés, Conejo, García-Bertrand and Romero (IEEE Trans. Power Syst., 2009), reformulated as an MPEC (strong duality, big-M) and as its single-level equivalent. The generation of two buses in each system is replaced by wind power with the same mean (Garver: buses 3 and 6; RTS-24: buses 7 and 16), and wind uncertainty is represented by Hong's 2m and 2m+1 point estimate schemes or by Monte Carlo scenario sets. Every plan is then evaluated exactly over the discrete wind distribution (2523 market clearings in Garver, 1323 in the RTS-24).

## Contents

| Folder | Content |
|---|---|
| `code/` | Bilevel model of Garcés et al. (2009) in Pyomo (`tnep_bilevel.py`): MPEC mode (`mpec`) and single-level mode (`single`); data reader (`bilevel_data.py`); builder of the data workbooks (`build_data.py`). |
| `data/` | Network, offer and bid data of Garcés et al. (2009) for Garver's system and the IEEE RTS-24; wind duration data of Heydari & Barforoushi (2024). |
| `data/uncertainty/` | Wind moments, empirical distribution, and PEM concentration points and weights used in the paper. |
| `pem/` | Uncertainty model and Hong's schemes (`uncertainty.py`), market scenarios (`cases.py`), one case of the paper (`bilevel_row.py`), batch runs (`run_all.py`), data export (`export_data.py`) and tables and figure of the results (`results_tables.py`). |
| `results/` | Raw results (`.json`, `.csv`, logs) of the main runs (`*_main_*`, folder `main/`) and of the sensitivity analysis (`*_sens_*`, folder `sens/`; `zp` = zero-price wind), plus a few preliminary runs that enter the reference of best plans. |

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

## Result files

Each `results/bilevel_<case>_r<correlation>_<tag>_<step>.json` contains one row per plan (`rows`: method, number of market clearings, plan, investment, in-sample objective, solver status, time, admissibility of the PEM set, exact objective and regret) and the exact evaluation of every plan (`evaluation`). Objectives are in M€/year.

## Data sources

- L. P. Garcés, A. J. Conejo, R. García-Bertrand, R. Romero, "A bilevel approach to transmission expansion planning within a market environment," IEEE Trans. Power Syst., 24(3), 2009.
- M. Heydari, T. Barforoushi (2024), wind data for Garver's system, Electric Power Systems Research 229:110182.
- J. C. Cepeda, M. A. Ríos (2021), moments of a 200 MW wind power plant on the IEEE RTS-24.

## Licence

MIT (see `LICENSE`). If you use this code, please cite the paper and the Zenodo archive (see `CITATION.cff`).

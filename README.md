# Robustness and Tail Relevance in Solvency Capital Estimation: A Diagnostic Framework

---

## Repository structure

```
src/
  dgp.py            Data-generating processes and contamination mechanisms
  diagnostics.py    Parameter influence score, Tail Impact Score, conflict index
  weights.py        Bootstrap resampling weight functions and weight ratio
  bootstrap.py      GLM fitting, bootstrap capital estimation, CAR, RelBias

run_simulation.py   Five simulation experiments
run_realdata.py     CAS Loss Reserve Database empirical analysis

tests/
  test_smoke.py     Smoke tests for all core functions

data/               Place CAS .rda files here before running run_realdata.py
outputs/            Results written here
requirements.txt
```

---

## Installation

```bash
git clone <repository-url>
cd <repository>
pip install -r requirements.txt
```

Python 3.10 or later recommended.

---

## Running the tests

```bash
python tests/test_smoke.py
```

---

## Running the simulation study

```bash
# All five experiments
python run_simulation.py

# Single experiment
python run_simulation.py --exp 1
python run_simulation.py --exp 2
python run_simulation.py --exp 3
python run_simulation.py --exp 4
python run_simulation.py --exp 5

# Quick pass (reduced replications)
python run_simulation.py --quick
```

Results saved as CSV files in `outputs/`.

---

## Running the real-data analysis

The analysis uses the CAS Loss Reserve Database. Download the data files:

```bash
mkdir -p data
wget https://github.com/Ractuary/casdata/raw/master/data/comauto.rda -P data/
wget https://github.com/Ractuary/casdata/raw/master/data/wkcomp.rda  -P data/
```

Then run:

```bash
python run_realdata.py
```

The script will auto-install `pyreadr` and auto-download the data files if
they are not already present.

Results saved to `outputs/realdata_results.csv`.

---

## Core objects

### Parameter Influence Score

```python
from src.diagnostics import parameter_influence
I_i = parameter_influence(glm_result, Y, X)
```

### Tail Impact Score

```python
from src.diagnostics import tail_impact_score
tis, tis_es, var_full, es_full = tail_impact_score(
    Y, X, glm_result, alpha=0.995, B=800
)
```

### Conflict Index

```python
from src.diagnostics import conflict_index
C_i = conflict_index(I_i, TIS_i)
```

### Weight Ratio

```python
from src.weights import all_weights, weight_ratio
ws = all_weights(I_i, TIS_i, Y)
wr = weight_ratio(ws['ifb'], TIS_i)
```

### Resampling strategies

| Key                 | Weight function                                              |
|---------------------|--------------------------------------------------------------|
| `classical`         | $w_i = 1$                                                    |
| `ifb`               | $w_i = \exp(-\kappa_1 I_i^*)$                               |
| `combined_penalty`  | $w_i = \exp(-\kappa_1 I_i^* - \kappa_2 T_i^*)$             |
| `tail_protected`    | $w_i = \exp(-\kappa_1 I_i^*)\exp(+\gamma\min(T_i^*, c))$   |
| `trimmed`           | $w_i = 1$ if $Y_i \in [\hat{q}_\rho, \hat{q}_{1-\rho}]$, else $0.05$ |

Default tuning: $\kappa_1 = \kappa_2 = \gamma = 1$, $c = 3$, $\rho = 0.05$.

---

## Licence

MIT

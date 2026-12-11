# Two-sided auto event-triggered impulsive control: numerical experiments

This repository contains the Python code and the generated outputs for the numerical section of the manuscript

> A. Zaidi, *Two-sided auto event-triggered impulsive control for exponential stabilization of reset-memory fractional-order systems*, AIMS Mathematics (manuscript Math-31812, under review).

The script simulates the reset-memory Caputo closed loop under the auto event-triggered mechanism (AETM) and under the fixed-offset mechanism used for comparison, on the fractional-order Ma-Chen financial system. It reproduces every table and every data figure of Section 4 of the manuscript.

## Requirements

Python 3.8 or later with NumPy and Matplotlib:

```
pip install -r requirements.txt
```

The outputs in this repository were produced with Python 3.13, NumPy 2.5 and Matplotlib 3.11.

## Usage

```
python aetm_fractional_numerics.py                 # full run, about 2 to 3 minutes
python aetm_fractional_numerics.py --quick         # Monte Carlo study with 30 initial states instead of 300
python aetm_fractional_numerics.py --only alarm robustness   # selected experiments
python aetm_fractional_numerics.py --out results   # write the outputs to another folder
```

Each run writes

- `figures/`: the PDF figures of the manuscript (and a PNG preview of each),
- `tables/`: the body rows of every table, in the LaTeX format used in the manuscript,
- `results.json`: all raw numbers.

The Monte Carlo study uses the fixed seed 2026, so the outputs are reproducible.

## Correspondence with the manuscript

| Option name | Function | Output in the manuscript |
|---|---|---|
| `constants` | `exp_constants` | Table 4.1 |
| `free` | `exp_free_motion` | Figure 1 and the sensitivity test of Section 4.1 |
| `certified` | `exp_certified` | Tables 4.2 and 4.3, Figure 2 |
| `stepsize` | `exp_step_size` | step-size check of Section 4.3 |
| `montecarlo` | `exp_monte_carlo` | Table 4.4 |
| `alarm` | `exp_alarm_factor` | Table 4.5, Figure 3 |
| `comparison` | `exp_comparison` | Table 4.6, Figure 4 |
| `robustness` | `exp_robustness` | Table 4.7, Figure 5 |
| `delay` | `exp_delay_order` | Table 4.8, Figure 6 |
| `critical` | `exp_critical_delay` | Table 4.9 |
| `eplus` | `exp_second_equilibrium` | Table 4.10, Figure 7 |

The file names of the figures are those used by the LaTeX source of the manuscript (`fig1a.pdf` to `fig6b.pdf`, `fig_sharp_a.pdf` to `fig_sharp_d.pdf`, `fig_robust_a.pdf`, `fig_robust_b.pdf`). Appendix C of the manuscript describes the structure of the code.

## Numerical method

On each inter-event interval the Caputo problem is solved with the fractional Adams-Bashforth-Moulton predictor-corrector scheme of Diethelm, Ford and Freed, restarted at every event as the reset-memory model requires. The triggering condition is tested at every time step, so the step size is also the monitoring step of the sampled mechanism.

## Citation

If you use this code, please cite the archived version on Zenodo (see `CITATION.cff`) and the article above.

## License

The code is distributed under the MIT License (see `LICENSE`).

## Contact

Abdelhamid Zaidi, Department of Mathematics, College of Science, Qassim University, Buraydah 51452, Saudi Arabia. Email: a.zaidi@qu.edu.sa. ORCID: [0000-0003-1305-4959](https://orcid.org/0000-0003-1305-4959).

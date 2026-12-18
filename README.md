# How They See

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366240.svg)](https://doi.org/10.5281/zenodo.25366240)

**What a latent-prediction learner chooses to measure.** Code, data and paper for a short study of a joint-embedding predictive (JEPA-style) learner that is trained together with its own noisy sensor, in a world where the best score of every sensor can be computed exactly.

Yuxiang Duan, University College London, December 2026. This is a research note, not a peer-reviewed paper: [paper/how_they_see.pdf](paper/how_they_see.pdf), also archived on Zenodo as a preprint, [doi:10.5281/zenodo.25366240](https://doi.org/10.5281/zenodo.25366240).

## Summary

A learner predicts its own summary of the next observation. When its sensor is trained with it, the learner also decides what to observe. In a ring world of 30 Gaussian AR(1) Fourier modes, read through four unit-gain readouts with additive noise, the best score of a sensor has a closed form: the canonical correlations $r$ of its readouts at consecutive times determine it, through the $d$ largest products $r^{2n}$ for a summary with $d$ nonlinear slots (Hermite products of the canonical variates). From this formula and 720 trained models:

- **Few nonlinear slots narrow the sensor.** With four nonlinear slots the optimal sensor reads fewer than 3.5 modes from a noise variance of 0.01, seventy times lower than for a linear summary (0.7): the square and the product of two well-measured slow modes outbid the linear features of further modes. With unlimited slots the transition returns to 0.45.
- **Trained sensors stop at resting points** (local optima) of the exact scores.
- **Timing decides between resting points.** A sensor that learns ten times faster than the encoder ends narrow with a second-order summary in 15 of 16 runs; a sensor released after the encoder has trained, in 1 of 48.
- **The anti-collapse penalty decides what is measured.** With SIGReg the summaries stay linear and the sensors wide; with a covariance penalty the summaries use squares and products.
- **The weakest term is missed.** Learned terms reach 85-100% of their exact values, but the weakest product is persistently absent. At a noise variance of 1 the best run with a movable sensor exceeds the best linear score by 8.6%, where the exact ceiling allows 17.6%.

## Repository

```
paper/                 the note: PDF, LaTeX source, bibliography and figures
src/
  exact_scores.py      exact scores, optimal sensors, resting points, rest test, race on the exact scores
  sensor_jepa.py       joint training of sensor, encoder and predictor (many independent models at once)
  paper_figures.py     Figures 1-6 from data/
  paper_tables.py      Tables 1-7 and the numbers quoted in Section 4 from data/
  linear_baseline.py   the linear baseline of Appendix B
configs/               training configurations, one file per batch of groups
data/
  sensors_opt.npz         optimal sensors (linear, 4 and 8 nonlinear slots) at the 8 training noise levels
  theory_staircases.json  optimal sensors at 36 noise levels for several summaries, worlds and readout counts
  landscape.json          resting points of the exact scores at the 8 training noise levels
  runs/                   one .json/.npz pair per training group (720 models in all)
```

## Requirements

Python 3.9 or later with NumPy, pandas, Matplotlib and PyTorch (`pip install -r requirements.txt`). Everything except training runs on a CPU. Tested with Python 3.13, PyTorch 2.16 (CPU), NumPy 2.5, pandas 3.0 and Matplotlib 3.11.

## Reproducing the paper

```bash
# Section 3: the numbers quoted from the stored optimal sensors and resting points (seconds)
python src/exact_scores.py check

# Figures 1-6, written into paper/figures/ (about a minute)
python src/paper_figures.py

# Tables 1-7 and the numbers quoted in Section 4, printed and written as CSV into recomputed/tables/
# (a few minutes on a CPU; --skip-slow leaves out Tables 1 and 6 and the climb of Table 5)
python src/paper_tables.py

# Appendix B: the linear baseline (about 5 minutes for 5,000 steps and 20 minutes for 20,000 on a CPU)
python src/linear_baseline.py --steps 5000 20000
```

The stored results of the exact scores can be recomputed; new files go to `recomputed/`, and `--out` sets another path:

```bash
python src/exact_scores.py optimal-sensors   # sensors_opt.npz (under a minute)
python src/exact_scores.py landscape         # landscape.json (a few minutes)
python src/exact_scores.py staircases        # theory_staircases.json (the longest: 36 noise levels, 21 searches)
python src/exact_scores.py race              # Table 6
```

## Training

```bash
python src/sensor_jepa.py --config configs/cfg_G2.json --sensors data/sensors_opt.npz --out runs_new [--only G_speed_d4]
```

Each group trains all of its models at once as one batch, in single precision; a GPU is advised for the network groups. For every group the script writes `<group>.json` (configuration, noise level, seed and sensor start of each model, evaluation) and `<group>.npz` (final sensors, sensor snapshots during training, loss curves and, for groups run with the final version of the script, the encoder and predictor weights). Repeated runs are statistically equivalent to the stored ones, not identical to them.

| Group | Configuration | Encoder | Penalty | d | Steps | Starts per noise level | Models |
|---|---|---|---|---|---|---|---|
| A_lin_cov | cfg_main_A | linear | covariance, 10 | 4 | 30k | R4 (first sampler) | 32 |
| F_lin_cov | cfg_F1 | linear | covariance, 10 | 4 | 30k | R4 (second sampler) | 32 |
| A_mlp_cov_d4 | cfg_main_A | 64 units | covariance, 10 | 4 | 80k | R6 L3 N3 FL3 FN3 | 144 |
| A_mlp_cov_d8 | cfg_main_A | 64 units | covariance, 10 | 8 | 80k | R4 L2 N2 FL2 FN2 | 96 |
| F_long_d4 | cfg_F1 | 64 units | covariance, 10 | 4 | 320k | R3 N3 FL3 FN3; noise 0.03 to 1 | 60 |
| H_wide_d4 | cfg_H | 128 units | covariance, 10 | 4 | 160k | FL2 FN2; noise 0.1, 0.3, 0.6 | 12 |
| G_speed_d4 | cfg_G2 | 64 units | covariance, 10 | 4 | 100k | R2 each with sensor learning rate x10, x1, x0.1 | 48 |
| G_warm_d4 | cfg_G2 | 64 units | covariance, 10 | 4 | 100k | R3 each with the sensor held still for 10k, 30k steps | 48 |
| F_mlp_sig005_d4 | cfg_F2 | 64 units | SIGReg, 0.05 | 4 | 80k | R4 L2 N2 FL2 FN2 | 96 |
| F_mlp_sig05_d4 | cfg_F2 | 64 units | SIGReg, 0.5 | 4 | 80k | R4 L2 N2 FL2 FN2 | 96 |
| H_long_sig005_d4 | cfg_H | 64 units | SIGReg, 0.05 | 4 | 160k | R2 N2 FN2; noise 0.03 to 0.6 | 24 |
| H_sig005_d8 | cfg_H | 64 units | SIGReg, 0.05 | 8 | 80k | R2 N1 FN1 | 32 |

Starts: R random, L linear optimum, N nonlinear optimum, FL and FN sensor held at the linear or nonlinear optimum. In the files, `mode` is `learn`, `init_lin`, `init_nl`, `freeze_lin` or `freeze_nl`; `@x10` and `@x0.1` mark a sensor learning-rate multiplier and `@warm10000` a sensor held still for the first 10,000 steps. Unless stated, the noise levels are 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1 and 3. The first sampler draws the mode amplitudes and projects them; the second draws the Gaussian pair of readouts directly from its covariance (`"sampler": "y"` in the configuration), which has the same joint law. The three A groups were run before encoder and predictor weights were saved.

`cfg_F1.json` and `cfg_F2.json` also list groups that were not run to the end and are not part of the data or the paper (F_mlp_cov_d4, F_mlp_cov_d8, F_mix_d4, F_fastS_d4, F_long_wide_d4, F_bigB_d4, F_long_sig005_d4, F_mlp_sig005_d8); `--only` selects groups.

### Evaluation fields

`eval` in each `<group>.json` holds, per model and computed on 400,000 fresh pairs: `J_ach`, the sum of squared canonical correlations between $z_t$ and $z_{t+1}$ (the achieved score); `w1`, `w2`, `w3`, the share of the whitened summary's variance explained by orthonormal Hermite functions of degree 1, 2 and 3 of the sensor's canonical variates (a summary is second-order when `w2` is at least 0.1); `r2_lin`, the mean linear R^2 of the summary on the raw readouts; `cov_dev`, the squared distance of the summary covariance from the identity; `pred`, the prediction loss; `skew_absmax`, `kurt_mean`, `kurt_max`, moments of the standardized summary; and `rho_sensor`, the canonical correlations of the sensor's readouts.

## Notes

- The exact-score computations run in double precision and reproduce the stored files: `optimal-sensors` recovers the stored optimal scores to within 1e-14.
- The rest test (Table 1) climbs each exact score for 3,000 steps from the trained sensor (Adam, learning rate 0.001, cosine schedule); the resting points of `landscape.json` come from 4,000-step climbs with learning rate 0.03.
- In Table 3 the three-term hand-built summary fills its fourth slot with a canonical variate of zero correlation. On the narrow sensor these variates span a two-dimensional noise subspace, and the estimated loss depends slightly on the direction chosen there; `paper_tables.py` prints the range over directions, which contains the value given in the paper.

## Citation

```bibtex
@misc{duan2026howtheysee,
  author    = {Yuxiang Duan},
  title     = {How They See: What a Latent-Prediction Learner Chooses to Measure},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25366240},
  url       = {https://doi.org/10.5281/zenodo.25366240},
  note      = {Preprint}
}
```

## License

MIT; see [LICENSE](LICENSE).

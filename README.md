# A Size-Based Added-Mass Correction for Air in Real-Time Cloth Simulation

Reproducibility code, potential-flow vortex-lattice solver, XPBD cloth solver and derived results for:

> **Roman Chekhmestruk, Olena Voitsekhovska, Mariia Sniadovska**  
> *A Size-Based Added-Mass Correction for Air in Real-Time Cloth Simulation*  
> Vinnytsia National Technical University, Ukraine

## Overview

Real-time cloth solvers (PBD/XPBD) typically represent air via velocity-dependent drag and wind, omitting the inertial mass of air accelerated with the cloth. For a hanging panel of width $W$ and length $L$ ($1/3 \le W/L \le 2$), a 3D potential-flow vortex-ring model gives the effective added mass per unit area:

$$\mu \approx 0.4\,\rho\sqrt{WL}, \qquad s = \frac{w}{w + \mu},$$

which is inserted into an existing XPBD solver by setting particle mass to $(w+\mu)A$ and scaling gravity by $s$.

## Repository Structure

```text
airledger_model/     3D quasi-vortex-lattice potential-flow & hanging-sheet Ritz eigenproblem
xpbd/                GPU (NVIDIA Warp) XPBD solver, float64 linearisation & camera observation operator
video/               Visual Vibrometry Lucas-Kanade extraction, ROI/quality rules, centroid & SSI-COV
scripts/
  compute_size_rule.py         Reproduces all 13 geometries x 3 weights (Fig. 1b, Table S1)
  check_panel_convergence.py   Vortex-lattice (225..2500 rings) & Ritz convergence (Table S2)
  run_xpbd_settings.py         Swinging frequency at four game quality presets (Table 3)
  run_mocap_replay.py          XPBD replay of the 64 Coltraro et al. (2025) mocap recordings
  summarize_mocap.py           Reproduces Table 1 and shaking/twisting statistics from results/
  analyze_video_fabrics.py     Reproduces Section 5.3, Fig. 4 and Table 2 from per-fabric CSV tables
  check_timing.py              GPU frame-time and active unilateral edge diagnostic (Sect. 5.4)
results/             Stored JSON outputs and per-fabric CSV tables behind all paper tables and figures
```

## Quick Verification (CPU only)

```bash
pip install -r requirements.txt
python scripts/summarize_mocap.py
python scripts/analyze_video_fabrics.py
python scripts/compute_size_rule.py
python scripts/check_panel_convergence.py
```

## GPU XPBD Reproduction (NVIDIA CUDA + Warp)

```bash
python scripts/run_xpbd_settings.py
python scripts/check_timing.py
python scripts/run_mocap_replay.py --data-zip path/to/tracking_dataset.zip --mode variants --iterations 2
python scripts/run_mocap_replay.py --data-zip path/to/tracking_dataset.zip --mode kscan
```

## Public Third-Party Datasets

Raw third-party datasets are not redistributed in this repository; download them directly from their original authors:

1. **Motion capture of moving cloth (64 recordings, 8 cloth samples):**  
   F. Coltraro and J. Borràs Sol (2025), *Tracking cloth deformation*, Zenodo:  
   <https://doi.org/10.5281/zenodo.14644526>
2. **Video of hanging fabrics (Visual Vibrometry & MIT Fabric Properties):**  
   A. Davis et al. (2015/2017): <http://www.visualvibrometry.com/cvpr2015/dataset.html>  
   K. L. Bouman et al. (2013): <https://people.csail.mit.edu/klbouman/pw/projects/materialproperties/dataset.html>

## License

Code in this repository is released under the MIT License (see `LICENSE`).

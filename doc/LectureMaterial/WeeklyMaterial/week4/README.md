# Quantum tunnelling with a physics-informed neural network

Teaching material for FYS5429/9429, Week 4.

## Files

- `schrodinger_tunnelling.py`: exact and finite-difference references, PINN,
  and supervised comparisons.
- `test_schrodinger_tunnelling.py`: six numerical regression tests.
- `schrodinger_tunnelling.txt`: output from all six demonstration sections.
- `schrodinger_tunnelling_results.json`: metrics and optimizer diagnostics
  from 18 PINN runs and 12 supervised fits.
- `schrodinger_tunnelling_data.npz`: arrays used in the figures.
- `schrodinger_tunnelling.pdf` and `.png`: overview figures.
- `schrodinger_pinn_slides/main.tex` and `main.pdf`: editable 27-slide Beamer
  source and compiled presentation. The theme, figures and table fragments
  are included in the same directory.
- `schrodinger_pinn_slides/build_results.py`: regenerates the slide figures
  and tables from the JSON and NPZ files in its parent directory.

## Running the Python examples

Dependencies: NumPy, SciPy, JAX and Matplotlib. Use an environment containing
all four packages. The supplied results use seed 0 and 64-bit JAX arithmetic. Tested with
Python 3.12.12, NumPy 2.3.5, SciPy 1.16.3, JAX 0.8.1 and Matplotlib 3.10.8.

```sh
python -m unittest -v test_schrodinger_tunnelling
python schrodinger_tunnelling.py 1 2
python schrodinger_tunnelling.py --output-dir results_seed0
python schrodinger_tunnelling.py 2 --seed 1 --output-dir results_seed1
```

Omitting the part numbers runs all six sections. Without `--output-dir`,
outputs are written beside the Python file. The complete recorded run took
approximately seven minutes on the test machine. Timing and optimization
trajectories depend on the environment.

## Building the slides

To regenerate figures and tables, put complete solver outputs beside the
Python file and run:

```sh
python schrodinger_pinn_slides/build_results.py
cd schrodinger_pinn_slides
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The included figures and table fragments allow compilation without running
Python. The presentation uses the `red_plain` theme from the Week 4 material.

## Interpreting results

`pinn()` returns the trained parameters, wavefunction, reflection and
transmission estimates, exact errors, separate equation and boundary losses,
independent residuals, normalized current, and an optimizer status record.
The exact solution is used only after PINN optimization. Each energy and
barrier width is trained separately.

The fixed training budgets are teaching examples. All 18 recorded PINN runs
reached the L-BFGS iteration limit; this is stated in their returned status
and in the presentation. Evaluate the physical diagnostics as well as the
training loss, particularly for small transmission probabilities.

`exact_coefficients()` returns `(r, A, B, t)` in the basis
`A*cosh(q*x) + B*sinh(q*x)/q`, with its continuous `A+B*x` limit at `E=V0`.
Thus `A=psi(0)` and `B=psi'(0)`.

## Placement

The intended destination is the existing
`FYS5429/doc/LectureMaterial/WeeklyMaterial/week4` directory. Place the solver
and test there and the entire `schrodinger_pinn_slides` subdirectory beside
them. The package does not modify other Week 4 lecture files.

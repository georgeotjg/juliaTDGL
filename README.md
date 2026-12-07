# juliaTDGL

Simulate multiband superconductors in three dimensions with the Julia package `TDGL`. The solver evolves the condensates and their self-consistent electromagnetic field on a Cartesian link lattice. A TOML file specifies the sample, materials, contacts and drive.

![Vortex motion in a notched sample for opposite directions of transport current](docs/img/vortex.gif)

The two panels show the same notched sample at equal current magnitude, `|J| = 0.44` in solver units. With positive applied drive (top), vortices enter at the notch and cross the sample. Reversing the current (bottom) suppresses crossings in the displayed interval. [Geometry and simulation parameters](docs/examples.html#wedge)

Version 2.2.0 supports rectangular Cartesian cells and a common CPU/CUDA launcher. [Numerical changes and hardware selection](docs/development.md)

## Run a small example

Use Julia 1.13.x, including on hosted notebooks with an older preinstalled runtime. From the distribution root, with a persistent working directory:

```sh
julia --project=gtdgl -e 'using Pkg; Pkg.instantiate()'
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact --resume
```

The example weakens a rectangular region and runs two short current ladders. Read `runs/contact/output/rungs_J+.csv` and `rungs_J-.csv` for the measured voltages at each current. The solver reads and writes JLD2 checkpoints. The states in `runs/contact/restart/` let you resume the calculation or inspect the band densities. Its short observation windows exercise the workflow. Measuring a physical critical current requires checking the observation time and mesh.

To plot the saved states, install Python with NumPy and Matplotlib and run the following command. Open `runs/contact/figures/REPORT.md` to see the figures. The animation above comes from the separate notched-box example.

```sh
julia --project=gtdgl gtdgl/scripts/figures.jl runs/contact
```

## Use the tools

Open `julia utilidades/scripts/tdgl_tui.jl` to launch a run, select a backend, or inspect saved output. The saved launch settings retain the selected backend on resume. Open `julia utilidades/editor/server.jl` to edit a shape locally. In the CLI, `--backend cuda` and `--require-gpu` both require functional NVIDIA hardware and reject CPU fallback. The menu’s `cuda` choice applies the same policy. Use `--backend auto` to allow an automatic CPU selection. [GPU setup and supported mechanisms](gpu/TDGLGPU/README.md)

The two guides describe the model and how to run it. The site includes their build sources. Historical two-band studies can be reproduced from their published tags. [Documentation](docs/index.html) · [Migration and classic capabilities](docs/migration.html) · [Previous public tree](https://github.com/georgeotjg/juliaTDGL/tree/e39ad62581dcb718e472de49eac0a5f540590f15)

# Reference states and their units

New runs store the complex band amplitudes, link phases and magnetic fields in JLD2. Link phases are dimensionless line integrals. Physical distances are expressed in the reference coherence length. Keep the grid, material and observation protocol with a checkpoint.

The seven JLD2 fixtures are in `gtdgl/test/golden/`. Five exercise short deterministic advances (production parameters, explicit advance, drag and heat); the other two hold ladder and geometry-mask references. Run `julia --project=gtdgl gtdgl/test/run.jl` from the repository root. Haswell exact comparisons use the Julia and BLAS settings in CI.

The [preceding public data directory](https://github.com/georgeotjg/juliaTDGL/tree/e39ad62581dcb718e472de49eac0a5f540590f15/data) also includes historical voltage lines and transport outputs in the 20 × 14 × 4 box and the scalar-potential Dirichlet fixture in the 16 × 10 × 4 box. The [original inventory](https://github.com/georgeotjg/juliaTDGL/blob/e39ad62581dcb718e472de49eac0a5f540590f15/data/README.md) gives their protocols. Select that revision when running the classic tests or regenerating fixtures with the classic code.

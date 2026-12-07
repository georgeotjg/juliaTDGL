#!/usr/bin/env bash
#SBATCH --job-name=gtdgl
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
# Submit from the extracted root after instantiating gtdgl on the cluster.
# sbatch examples/slurm_job.sh examples/contact/run.toml runs/contact
# sbatch examples/slurm_job.sh examples/contact/run.toml runs/contact --resume
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
config=${1:?supply a run TOML}
out=${2:?supply a persistent, run-specific output directory}
shift 2
[[ $# == 0 || ( $# == 1 && $1 == --resume ) ]] || exit 2
exec julia --startup-file=no --project=gtdgl gtdgl/scripts/run.jl "$config" --dir "$out" "$@"

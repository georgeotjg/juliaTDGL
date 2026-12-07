#!/usr/bin/env bash
# Pin a command to a CPU set, one Julia thread and one BLAS thread. Does not change the kernel or
# the result (bit-identical with or without pinning).
#
#   utilidades/scripts/pin_cpu.sh 0 julia --project=gtdgl gtdgl/test/runtests.jl
set -euo pipefail
cpus="${1:?usage: pin_cpu.sh CPUSET command...}"
shift
export JULIA_CPU_THREADS=1
export JULIA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1   # one core per run: more OpenBLAS threads only oversubscribe
export JULIA_UNBUFFERED=1
exec taskset -c "$cpus" stdbuf -oL -eL "$@"

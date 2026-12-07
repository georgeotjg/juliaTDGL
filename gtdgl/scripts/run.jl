# One run from a file:  OPENBLAS_NUM_THREADS=1 julia --project=gtdgl gtdgl/scripts/run.jl RUN.toml [--backend auto|cpu|cuda|ka-cpu] [--require-gpu] [--dir OUT] [--resume] [--polarity +|-]
using TDGL, LinearAlgebra, Printf, TOML
include("backend.jl")
BLAS.set_num_threads(1)
if isempty(ARGS) || ARGS[1] in ("-h", "--help")
    println("usage: julia --project=gtdgl gtdgl/scripts/run.jl RUN.toml [--backend auto|cpu|cuda|ka-cpu] [--require-gpu] [--dir OUT] [--resume] [--polarity +|-]\n",
            "Writes run.toml, output/rungs_J+.csv, output/rungs_J-.csv, output/summary.json and restart/.\n",
            "  --require-gpu  equivalent to --backend cuda (requires working CUDA, forbids CPU fallback)\n",
            "  --resume       continue from the checkpoints in the folder (STOP.txt there stops a run after the current point)\n",
            "  --polarity +   one polarity only (two processes into the same folder run both in parallel; the second to end\n",
            "                 writes the summary)")
    exit(0)
end
flags, override = LaunchBackend.cli_options(ARGS)
raw = TOML.parsefile(first(flags))
diridx = findfirst(==("--dir"),flags)
folder = diridx === nothing ? get(get(raw,"run",Dict()),"out_dir","") : flags[diridx+1]
policy = LaunchBackend.requested(raw,folder,override)
effective = LaunchBackend.resolve(policy,raw["mesh"])
println("backend request=$policy selected=$effective")
if effective != "cpu"
    gpu = joinpath(LaunchBackend.GPU_PROJECT,"scripts","run_gpu.jl")
    mode = effective == "cuda" ? ["--require-gpu"] : ["--cpu-backend","--strict-backend"]
    cmd = `$(Base.julia_cmd()) --project=$(LaunchBackend.project()) $gpu $flags $mode`
    proc = run(ignorestatus(addenv(cmd,"TDGL_LAUNCH_POLICY"=>policy)))
    exit(success(proc) ? 0 : 1)
end
i = findfirst(==("--dir"), flags)
out = i === nothing ? nothing : flags[i + 1]
k = findfirst(==("--polarity"), flags)
pol = k === nothing ? :both : flags[k + 1] in ("+", "pos", "J+") ? :pos : flags[k + 1] in ("-", "neg", "J-") ? :neg :
      error("--polarity is + or -")
include("execution_record.jl")
receipt = launch_record(flags[1], out, pol, "--resume" in flags)
r = run_config(flags[1]; out_dir=out, resume="--resume" in flags, polarity=pol, launch_backend=policy)
save_launch_record(receipt, Dict("backend"=>"native CPU", "requested"=>policy))
if r.brackets === nothing
    println("this polarity ended; the other is still running (or stopped): its process writes the summary")
    exit(0)
end
b = r.brackets
f(x) = isnan(x) ? "?" : isinf(x) ? "∞" : @sprintf("%.4g", x)
@printf("Ic+ in (%s, %s]   |Ic-| in (%s, %s]   eta = %s %%  [%s, %s]%s\n", f(b.pos.lo), f(b.pos.hi),
        f(b.neg.lo), f(b.neg.hi), f(b.eta[1]), f(b.eta[2]), f(b.eta[3]),
        (b.pos.ok && b.neg.ok) ? "" : "  (undecided rungs inside a bracket: re-measure them)")
# with t_confirm_GL the onset quoted is the one of the delay (the silent end followed that long)
if r.summary["protocol"]["t_confirm_GL"] > 0
    d = b.delay
    @printf("by the delay: Ic+ in (%s, %s]   |Ic-| in (%s, %s]   eta = %s %%  [%s, %s]\n", f(d.pos.lo), f(d.pos.hi),
            f(d.neg.lo), f(d.neg.hi), f(d.eta[1]), f(d.eta[2]), f(d.eta[3]))
end

module LaunchBackend
using TOML

const GPU_PROJECT = normpath(joinpath(@__DIR__, "..", "..", "gpu", "TDGLGPU"))
const choices = ("auto", "cpu", "cuda", "ka-cpu")
# A launch heuristic based on sample cells, independently overridable per run.
const AUTO_MIN_CELLS = 48*24*12
project() = abspath(get(ENV, "TDGL_CUDA_PROJECT", GPU_PROJECT))

# Consume the hardware selection here and forward only common run options.
function cli_options(args)
    flags = [first(args)]
    backend = nothing
    strict_cuda = false
    i = 2
    while i <= length(args)
        opt = args[i]
        if opt in ("--backend", "--dir", "--polarity")
            i < length(args) && !startswith(args[i+1], "--") || throw(ArgumentError("$opt requires a value"))
            value = args[i+1]
            if opt == "--backend"
                backend === nothing || throw(ArgumentError("duplicate --backend"))
                backend = value
            else
                append!(flags, (opt, value))
            end
            i += 2
        elseif opt == "--require-gpu" || opt == "--resume"
            opt == "--require-gpu" ? (strict_cuda = true) : push!(flags, opt)
            i += 1
        else
            throw(ArgumentError("unknown launch option $opt"))
        end
    end
    if strict_cuda
        backend in (nothing, "cuda") || throw(ArgumentError("--require-gpu conflicts with --backend $backend"))
        backend = "cuda"
    end
    return flags, backend
end

function requested(raw, out, override=nothing)
    run = get(raw,"run",Dict())
    defaults = isempty(out) ? "" : joinpath(out,"scheme_defaults.toml")
    saved = isfile(defaults) ? get(TOML.parsefile(defaults),"backend","cpu") : "cpu"
    backend = something(override,get(run,"backend",saved))
    backend in choices || throw(ArgumentError("unknown backend $backend (choose auto, cpu, cuda or ka-cpu)"))
    backend
end

function cuda_available()
    isfile(joinpath(project(),"Project.toml")) || return false
    probe = """
        Base.find_package("CUDA") === nothing && exit(42)
        using CUDA
        exit(CUDA.functional() ? 0 : 42)
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(project()) -e $probe`
    p = run(ignorestatus(cmd))
    success(p) && return true
    p.exitcode == 42 || error("CUDA probe failed with exit code $(p.exitcode)")
    false
end

function resolve(backend, mesh, probe=cuda_available)
    backend == "auto" || return backend
    cells = prod(big(mesh[key]) for key in ("nx","ny","nz"))
    cells >= AUTO_MIN_CELLS && probe() ? "cuda" : "cpu"
end
end

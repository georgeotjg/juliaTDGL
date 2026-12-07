# One receipt per completed launcher invocation, including a clean stop or a resume.
# Kept outside the hot loop and the restart format.
using Dates, SHA, TOML

function launch_record(input, out, polarity, resume)
    folder = if isnothing(out)
        run = get(TOML.parsefile(input), "run", nothing)
        run isa AbstractDict || return nothing  # load_config reports invalid run files
        get(run, "out_dir", "")
    else
        out
    end
    isempty(folder) && return nothing
    record = Dict{String,Any}("started_utc"=>string(now(UTC)), "julia"=>string(VERSION),
        "input_sha256"=>bytes2hex(open(sha256,input)), "polarity"=>string(polarity),
        "resume"=>resume, "host_cpu"=>Sys.CPU_NAME, "julia_threads"=>Threads.nthreads(),
        "blas_threads"=>BLAS.get_num_threads(), "solver"=>TDGL._code_identity())
    project = Base.active_project()
    if !isnothing(project)
        manifest = Base.project_file_manifest_path(project)
        record["project_sha256"] = bytes2hex(open(sha256,project))
        if !isnothing(manifest) && isfile(manifest)
            record["environment_manifest_sha256"] = bytes2hex(open(sha256,manifest))
        end
    end
    signs = polarity === :both ? ("J+","J-") : (polarity === :pos ? "J+" : "J-",)
    checkpoints = Dict(sign=>joinpath(folder,"restart","state_$sign.jld2") for sign in signs)
    if resume
        record["input_checkpoints_sha256"] = checkpoint_hashes(checkpoints)
    end
    (;folder,record,checkpoints)
end

checkpoint_hashes(paths) = Dict(sign=>bytes2hex(open(sha256,path)) for (sign,path) in paths if isfile(path))

function save_launch_record(started, backend)
    isnothing(started) && return
    started.record["output_checkpoints_sha256"] = checkpoint_hashes(started.checkpoints)
    # Per-polarity sidecars belong to the ladder writer. STATUS.txt can be shared by two processes.
    started.record["ladder_status"] = Dict(sign => (isfile(path*".status") ?
        strip(read(path*".status",String)) : "unrecorded") for (sign,path) in started.checkpoints)
    started.record["execution"] = backend
    started.record["finished_utc"] = string(now(UTC))
    dir = mkpath(joinpath(started.folder,"output","executions"))
    path, io = mktemp(dir; cleanup=false)
    try
        TOML.print(io,started.record;sorted=true)
        close(io)
        mv(path,path*".toml")
    finally
        isopen(io) && close(io)
        isfile(path) && rm(path)
    end
end

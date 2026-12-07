# The menu may manage a run it launched outside utilidades/runs; archives remain read-only.
using TDGLTUI, Test
const TUI = TDGLTUI
@testset "cold menu startup is read-only" begin
    mktempdir() do tmp
        # Copy the menu into a minimal installation with a harmless launcher.
        root = joinpath(tmp, "installation")
        project = joinpath(root, "utilidades", "tui")
        scripts = joinpath(root, "utilidades", "scripts")
        examples = joinpath(root, "gtdgl", "examples")
        for dir in (project, scripts, examples, joinpath(root, "gtdgl", "scripts"))
            mkpath(dir)
        end
        cp(joinpath(dirname(@__DIR__), "src"), joinpath(project, "src"))
        cp(joinpath(dirname(@__DIR__), "Project.toml"), joinpath(project, "Project.toml"))
        cp(joinpath(TUI.GTDGL, "scripts", "backend.jl"), joinpath(root,"gtdgl","scripts","backend.jl"))
        cp(joinpath(TUI.UTILITIES, "scripts", "tdgl_tui.jl"), joinpath(scripts, "tdgl_tui.jl"))
        write(joinpath(examples, "demo.toml"), "# example\n")
        touch(joinpath(root, "gtdgl", "scripts", "run.jl"))
        launcher = joinpath(scripts, "pin_cpu.sh")
        write(launcher, "#!/bin/sh\nexit 1\n")
        chmod(launcher, 0o755)

        cwd = mkpath(joinpath(tmp, "cwd"))
        config = mkpath(joinpath(tmp, "config"))
        entry = joinpath(scripts, "tdgl_tui.jl")
        cmd = `$(Base.julia_cmd()) -t1 --startup-file=no --compiled-modules=yes --project=$project $entry --once --all`
        proc = addenv(Cmd(cmd; dir=cwd), "JULIA_DEPOT_PATH" => joinpath(tmp, "depot") * ":",
                      "XDG_CONFIG_HOME" => config, "TDGL_TUI_EXTRA" => "")
        run(pipeline(proc; stdout=devnull))
        @test isempty(readdir(cwd))
        @test isempty(readdir(config))
        @test all(!(".tdgl-tui-run" in files) for (_, _, files) in walkdir(root))
    end
end
@testset "software and run discovery roots" begin
    expected = isdefined(TUI, :COLAB_SH) ? dirname(realpath(TUI.SOFTWARE)) : realpath(TUI.SOFTWARE)
    @test TUI.BASE == expected
    @test isfile(TUI.EDITOR)
    @test isfile(TUI.GTDGL_RUN)
    @test basename(TUI.UTILITIES) == "utilidades"
    @test basename(TUI.GTDGL) == "gtdgl"
    if !isempty(TUI.WORKSPACE.relocated)
        for (old, current) in TUI.WORKSPACE.relocated
            @test TUI._realpath(old) == realpath(current)
            @test TUI._realpath(joinpath(old, "runs")) == realpath(joinpath(current, "runs"))
        end
    end
end
@testset "any-band window results" begin
    mktempdir() do dir
        write(joinpath(dir, "run_info.txt"), "t_cycle=1.0\n")
        write(joinpath(dir, "j_history.csv"),
            "time,pol,J,V,conv,it,Nv_s,Nv_p,psi_p2,onset_class\n" *
            "now,J+,0.1,0,F,20,0,0,1,S\n" *
            "now,J+,0.2,0,*,20,0,0,1,U\n" *
            "now,J+,0.3,4,V,20,0,0,1,D\n")
        text = join(TUI.quick_result(dir), "\n")
        @test occursin("Ic+ ∈ (0.1, 0.3)", text)
        @test occursin("(any band)", text) && occursin("undecided: +0.2", text)
    end
end
@testset "managed run and archive distinction" begin
    mktempdir() do work
        personal = joinpath(work, "personal"); archive = joinpath(work, "archive")
        default = joinpath(work, "default")
        for d in (personal, archive, default)
            mkpath(d); write(joinpath(d, "STATUS.txt"), "test done\n")
        end
        write(joinpath(personal, ".tdgl-tui-run"), "release 2 run launched by the terminal menu\n")
        empty!(TUI.ROOTS); append!(TUI.ROOTS, (default, personal, archive))
        rows = TUI.collect_runs()
        row(d) = only(filter(r -> r["dir"] == d, rows))
        @test !row(default)["frozen"]
        @test !row(personal)["frozen"]
        @test row(archive)["frozen"]
        @test TUI._managed_gtdgl(personal)
        @test !TUI._managed_gtdgl(archive)
        @test !row(personal)["on"]
        @test row(personal)["tag"] == "personal"
        alias = joinpath(work, "default_alias")
        symlink(default, alias; dir_target=true)
        push!(TUI.ROOTS, alias)
        @test count(r -> TUI._realpath(r["dir"]) == default, TUI.collect_runs()) == 1
        @test TUI._dentro(joinpath(alias, "STATUS.txt"), default)
        write(joinpath(personal,"run.toml"),"# stopped before the first checkpoint\n")
        @test TUI._es_gtdgl(personal)
        @test_throws ArgumentError TUI._gtdgl_spawn(archive,"unused.toml","0")
        @test !isfile(joinpath(archive,".tdgl-tui-run"))
        @test !isfile(joinpath(archive,"launch.txt"))
        @test_throws ArgumentError TUI._gtdgl_spawn(archive,"unused.toml","0";resume=true)
        # Resolve XDG at runtime, rather than caching the build machine's directory.
        withenv("XDG_CONFIG_HOME" => joinpath(work, "config_a")) do
            TUI._cambiar_carpeta(personal, false)
            @test TUI._carpetas_guardadas() == [personal]
        end
        withenv("XDG_CONFIG_HOME" => joinpath(work, "config_b")) do
            @test isempty(TUI._carpetas_guardadas())
            TUI._cambiar_carpeta(archive, false)
            @test TUI._carpetas_guardadas() == [archive]
        end
    end
end

@testset "explicit run outside the watched folders" begin
    mktempdir() do tmp
        runpath=mkpath(joinpath(tmp,"outside"))
        write(joinpath(runpath,"STATUS.txt"),"both polarities done\n")
        entry=joinpath(TUI.UTILITIES,"scripts","tdgl_tui.jl")
        cmd=addenv(`$(Base.julia_cmd()) -t1 --startup-file=no $entry $runpath`,
                   "XDG_CONFIG_HOME"=>joinpath(tmp,"config"),"TDGL_TUI_EXTRA"=>"")
        details=read(pipeline(cmd;stdin=devnull),String)
        @test occursin("both polarities done",details)
        @test !isdir(joinpath(tmp,"config"))
    end
end

@testset "native and strict CUDA launches" begin
    mktempdir() do dir
        file=joinpath(dir,"run.toml")
        write(joinpath(dir,"launch.txt"),"cpus=3,4\n")
        @test TUI._launch_settings(dir)==(;cpus="3,4",hardware="cpu")
        native=TUI._launch_commands(dir,file,"3,4","cpu",false)
        @test length(native)==2 && last.(native)==["+","-"]
        @test all(cmd->TUI.GTDGL_RUN in cmd && !("--require-gpu" in cmd),native)
        write(joinpath(dir,"launch.txt"),"cpus=3,4\nbackend=cuda\n")
        opt=TUI._launch_settings(dir)
        cuda=only(TUI._launch_commands(dir,file,opt.cpus,opt.hardware,true))
        @test cuda[2]=="3,4" && TUI.GTDGL_RUN in cuda
        @test cuda[findfirst(==("--backend"),cuda)+1] == "cuda" && "--resume" in cuda && !("--polarity" in cuda)
        @test !("--cpu-backend" in cuda)
        withenv("TDGL_CUDA_PROJECT" => dir) do
            @test_throws ArgumentError TUI._launch_commands(dir,file,"3","cuda",true)
            write(joinpath(dir,"Project.toml"),"[deps]\n")
            cmd = only(TUI._launch_commands(dir,file,"3","cuda",true))
            @test "--project=$(TUI.GTDGL)" in cmd && TUI.GTDGL_RUN in cmd && cmd[findfirst(==("--backend"),cmd)+1] == "cuda"
        end
        @test_throws ArgumentError TUI._launch_commands(dir,file,"3","unknown",false)
    end
end

@testset "Editor help exits before server setup" begin
    for flag in ("-h", "--help")
        mktemp() do _, io
            redirect_stdout(io) do
                TDGLTUI.editor_main([flag, "--port", "invalid"])
            end
            seekstart(io)
            @test occursin("--idle MIN", read(io, String))
        end
    end
end

@testset "Backend selection for a run" begin
    backend = TUI.LaunchBackend
    @test backend.cli_options(["run.toml","--require-gpu","--resume"]) == (["run.toml","--resume"],"cuda")
    @test backend.cli_options(["run.toml","--backend","cuda","--require-gpu"]) == (["run.toml"],"cuda")
    for other in ("cpu", "ka-cpu", "auto")
        @test_throws ArgumentError backend.cli_options(["run.toml","--backend",other,"--require-gpu"])
    end
    @test_throws ArgumentError backend.cli_options(["run.toml","--require-gup"])
    mktempdir() do dir
        raw = Dict("run"=>Dict{String,String}())
        write(joinpath(dir,"scheme_defaults.toml"), "backend = \"ka-cpu\"\n")
        @test backend.requested(raw,dir) == "ka-cpu"
        raw["run"]["backend"] = "auto"
        @test backend.requested(raw,dir) == "auto"
        @test backend.requested(raw,dir,"cpu") == "cpu"
        @test_throws ArgumentError backend.requested(raw,dir,"invalid")
        mesh = Dict("nx"=>12,"ny"=>8,"nz"=>4)
        @test backend.resolve("auto",mesh,()->error("unnecessary probe")) == "cpu"
        mesh["nx"]=2048
        @test backend.resolve("auto",mesh,()->false) == "cpu"
        @test backend.resolve("auto",mesh,()->true) == "cuda"
        for policy in ("auto","ka-cpu")
            cmd = only(TUI._launch_commands(dir,"run.toml","1,2",policy,true))
            @test "--backend" in cmd && policy in cmd && "--resume" in cmd
        end
    end
end

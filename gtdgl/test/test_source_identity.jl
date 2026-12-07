using Test, TDGL

@testset "source and distribution identity" begin
    mktempdir() do root
        pkg = joinpath(root, "bundle", "gtdgl")
        mkpath(joinpath(pkg,"src"))
        write(joinpath(pkg,"Project.toml"), "name = \"Example\"\n")
        entry = joinpath(pkg,"src","TDGL.jl")
        write(entry, "module Example end\n")
        initial = TDGL._code_identity(pkg)
        @test initial["commit"] == "unknown"
        @test length(initial["solver_source_sha256"]) == 64
        run(`git -C $root init -q`)
        run(`git -C $root -c user.name=test -c user.email=test@invalid commit --allow-empty -qm parent`)
        @test TDGL._code_identity(pkg) == initial
        sums = joinpath(dirname(pkg),"SHA256SUMS")
        write(sums, "unrelated file\n")
        @test !haskey(TDGL._code_identity(pkg),"distribution_manifest_sha256")
        write(sums, repeat("0",64)*"  gtdgl/Project.toml\n")
        id = TDGL._code_identity(pkg)
        @test length(id["distribution_manifest_sha256"]) == 64
        write(entry,"module Changed end\n")
        @test TDGL._code_identity(pkg)["solver_source_sha256"] != id["solver_source_sha256"]
        run(`git -C $pkg add -- src/TDGL.jl Project.toml`)
        run(`git -C $root -c user.name=test -c user.email=test@invalid commit -qm package`)
        @test TDGL._git_rev(pkg) == readchomp(`git -C $root rev-parse --short HEAD`)
        write(entry, "module ChangedAgain end\n")
        @test endswith(TDGL._git_rev(pkg), "+dirty")
    end
end

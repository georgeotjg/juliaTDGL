# Compare a browser-exported rectangular geometry with the independent Julia rasterizer.
# julia --project=gtdgl utilidades/editor/test_rectangular.jl PATH_TO_BROWSER_OUTPUT
using TDGL, Test, TOML
root = only(ARGS)
r = TOML.parsefile(joinpath(root, "run.toml"))["mesh"]
g = Grid(r["nx"], r["ny"], r["nz"]; dx=r["dx"],dy=r["dy"],dz=r["dz"],buf=r["buf"])
cfg = GeomSpec(GEOM_MODE="CUSTOM", geom_file=joinpath(root,"rectangular.toml"),inj_margin=0)
m = build_masks(cfg,g)
e = TOML.parsefile(joinpath(root,"expected.toml"))
box=(g.x1:g.x2,g.y1:g.y2,g.z1:g.z2)
@testset "Rectangular editor → Julia raster" begin
    f = ones(size(m.f)); vac = falses(size(m.f))
    TDGL.rasterize_shape!(f, TDGL.read_shape(cfg.geom_file), g; vac)
    @test vec(f[box...]) == e["f"]
    @test Int.(vec(vac[box...])) == e["vac"]
    @test count(vac) == 1
    # The first sample plane is a Neumann ghost. build_masks copies its
    # adjacent interior plane; it is not another editable physical voxel.
    expected_vac = copy(vac)
    for (axis, lo, hi) in ((1,g.x1,g.x2),(2,g.y1,g.y2),(3,g.z1,g.z2))
        selectdim(expected_vac,axis,lo) .= selectdim(expected_vac,axis,lo+1)
        selectdim(expected_vac,axis,hi+1) .= selectdim(expected_vac,axis,hi)
    end
    @test m.vac == expected_vac
    @test count(m.vac) == 4
    for I in findall(m.vac)
        i,j,k = Tuple(I)
        @test m.τx[i-1,j,k] == m.τx[i,j,k] == 0
        @test m.τy[i,j-1,k] == m.τy[i,j,k] == 0
        @test m.τz[i,j,k-1] == m.τz[i,j,k] == 0
    end
end

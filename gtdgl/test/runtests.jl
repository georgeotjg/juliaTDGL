using Test, TDGL

@testset "TDGL 2" begin
    include("test_regression12.jl")
    include("test_geometry.jl")
    include("test_io.jl")
    include("test_protocol.jl")
    include("test_protocol_modes.jl")
    include("test_config.jl")
    include("test_source_identity.jl")
    include("test_resume_seed.jl")
    include("test_link_rotations.jl")
    include("test_physics.jl")
    include("test_drag_qp.jl")
    include("test_qp_islands.jl")
    include("test_drag_vacuum.jl")
    include("test_heat_qp.jl")
    include("test_regional_joule.jl")
    include("test_pcg_zero_rhs.jl")
    include("test_openbc.jl")
    include("test_orthorhombic.jl")
    include("test_flux_aperture.jl")
    include("test_materials.jl")
end

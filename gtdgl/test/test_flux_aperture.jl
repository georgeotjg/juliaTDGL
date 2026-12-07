using Test, TDGL

@testset "Signed flux through a finite rectangular aperture" begin
    gr=Grid(6,5,4;dx=.5,dy=.25,dz=.75,buf=2)
    field=fill(2.,gr.Nx,gr.Ny,gr.Nz+1)
    measure(x,y;k=gr.z1)=rectangular_flux(field,gr,k;x,y)
    @test measure((-.125,.875),(.0625,.6875)) == 1.25
    @test measure(((1-gr.x1)*gr.dx,(gr.Nx+1-gr.x1)*gr.dx),
                  ((1-gr.y1)*gr.dy,(gr.Ny+1-gr.y1)*gr.dy)) == 2gr.Nx*gr.Ny*gr.dx*gr.dy
    field[gr.x1,gr.y1,gr.z1]=-3.
    @test measure((-.25,.25),(-.125,.125)) == 2*.5*.25-5*.25*.125
    @test measure((0.,1.),(0.,.5)) == sum(field[gr.x1:gr.x1+1,gr.y1:gr.y1+1,gr.z1])*gr.dx*gr.dy
    @test measure((-.25,.25),(-.125,.125);k=gr.z1+1) == 2*.5*.25
    @test_throws ArgumentError measure((-2.,0.),(0.,.1))
    @test_throws ArgumentError measure((1.,1.),(0.,.1))
    @test measure((prevfloat(.5),nextfloat(.5)),(0.,.25)) == (-3*(.5-prevfloat(.5))+2*(nextfloat(.5)-.5))*.25
    @test_throws ArgumentError measure((0.,.5,1.),(0.,.1))
    @test_throws BoundsError measure((0.,1.),(0.,.1);k=0)
    @test_throws DimensionMismatch rectangular_flux(field[:,:,1:1],gr,1;x=(0.,1.),y=(0.,.1))
end

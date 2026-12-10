module TDGLGPUCUDAExt

using TDGLGPU
using CUDA
using CUDA.CUBLAS
using CUDA.CUFFT
using LinearAlgebra
using KernelAbstractions
using TDGLGPU: TDGL

function _cublas_dim2_f32!(A2::CuArray{Float32,3}, A1::CuArray{Float32,3}, P::CuArray{Float32,2}, tr::Bool)
    m1, n2, n3 = size(A1)
    m2 = size(A2, 2)
    tB = tr ? 'T' : 'N'
    ldb = tr ? m2 : n2
    CUBLAS.cublasSgemmStridedBatched(
        CUBLAS.handle(), 'N', tB, m1, m2, n2,
        1.0f0, A1, m1, Int64(m1 * n2),
        P, ldb, Int64(0),
        0.0f0, A2, m1, Int64(m1 * m2), n3,
    )
    A2
end


# CUDA-only free-space convolution. CPU and KA-CPU keep the FFTW path.
# CPU OpenBC owns the cadence and serializable ramp; all recomputation arrays
# stay on device. The ramp is synchronized to the host only at cycle boundaries.
struct CUDAOpen{R,C,J,F,I}
    ob::TDGL.OpenBC
    old::NTuple{3,R}
    new::NTuple{3,R}
    buf::NTuple{3,R}
    spectrum::NTuple{3,C}
    green::NTuple{3,C}
    Jbar::J
    forward::F
    inverse::I
end
function TDGLGPU._make_open(backend::CUDA.CUDABackend, ob::TDGL.OpenBC)
    buf=map(CuArray,ob.buf)
    green=map(CuArray,ob.Ghat)
    spectrum=map(similar,green)
    forward=map(CUFFT.plan_rfft,buf)
    inverse=ntuple(c->CUFFT.plan_irfft(spectrum[c],size(buf[c],1)),3)
    CUDAOpen(ob,map(CuArray,ob.old),map(CuArray,ob.new),buf,spectrum,green,CuArray(ob.Jbar),forward,inverse)
end
function TDGLGPU._open_up!(o::CUDAOpen,gs)
    for c in 1:3
        copyto!(o.old[c],o.ob.old[c]);copyto!(o.new[c],o.ob.new[c])
    end
    nothing
end
function TDGLGPU._open_down!(o::CUDAOpen,gs)
    for c in 1:3
        copyto!(o.ob.old[c],o.old[c]);copyto!(o.ob.new[c],o.new[c])
    end
    nothing
end

@kernel function _open_source!(bx,by,bz,@Const(hx),@Const(hy),@Const(hz),@Const(Jbar),nx,ny,nz,dx,dy,dz,k2,HJ)
    i,j,k=@index(Global,NTuple)
    @inbounds begin
        if 2<=i<=nx-1 && 2<=j<=ny && 2<=k<=nz
            bx[i,j,k]=k2*((hz[i,j,k]-hz[i,j-1,k])/dy-(hy[i,j,k]-hy[i,j,k-1])/dz)-HJ*Jbar[j,k]
        end
        if 2<=i<=nx && 2<=j<=ny-1 && 2<=k<=nz
            by[i,j,k]=k2*((hx[i,j,k]-hx[i,j,k-1])/dz-(hz[i,j,k]-hz[i-1,j,k])/dx)
        end
        if 2<=i<=nx && 2<=j<=ny && 2<=k<=nz-1
            bz[i,j,k]=k2*((hy[i,j,k]-hy[i-1,j,k])/dx-(hx[i,j,k]-hx[i,j-1,k])/dy)
        end
    end
end
@kernel function _open_faces!(hx,hy,hz,@Const(px),@Const(py),@Const(pz),nx,ny,nz,dx,dy,dz)
    i,j,k=@index(Global,NTuple)
    @inbounds begin
        if i<=nx+1 && j<=ny && k<=nz && (j==1 || j==ny || k==1 || k==nz)
            hx[i,j,k]=((pz[i,j+1,k]-pz[i,j,k])-py[i,j,k+1]+py[i,j,k])/(dy*dz)
        end
        if i<=nx && j<=ny+1 && k<=nz && (k==1 || k==nz || i==1 || i==nx)
            hy[i,j,k]=((px[i,j,k+1]-px[i,j,k])-pz[i+1,j,k]+pz[i,j,k])/(dz*dx)
        end
        if i<=nx && j<=ny && k<=nz+1 && (j==1 || j==ny || i==1 || i==nx)
            hz[i,j,k]=((py[i+1,j,k]-py[i,j,k])-px[i,j+1,k]+px[i,j,k])/(dx*dy)
        end
    end
end
function TDGLGPU._open_update!(o::CUDAOpen,g::TDGLGPU.GState,gs,HJ::Float64)
    ob=o.ob;gr=gs.st.grid
    first=ob.count<0
    ob.count+=1
    if ob.count>=ob.every || first
        for c in 1:3
            copyto!(o.old[c],o.new[c]);fill!(o.buf[c],0.)
        end
        nx,ny,nz=gr.Nx,gr.Ny,gr.Nz
        TDGLGPU._launch(gs,_open_source!,(nx+1,ny+1,nz+1),o.buf...,g.hx,g.hy,g.hz,o.Jbar,
                        nx,ny,nz,gr.dx,gr.dy,gr.dz,gs.st.model.κ^2,HJ)
        for c in 1:3
            mul!(o.spectrum[c],o.forward[c],o.buf[c])
            o.spectrum[c] .*= o.green[c]
            mul!(o.buf[c],o.inverse[c],o.spectrum[c])
        end
        TDGLGPU._launch(gs,_open_faces!,(nx+1,ny+1,nz+1),o.new...,o.buf...,nx,ny,nz,gr.dx,gr.dy,gr.dz)
        if first
            for c in 1:3;copyto!(o.old[c],o.new[c]);end
        end
        ob.count=0
    end
    g
end

function __init__()
    TDGLGPU._DIM2_F32_HOOK[] = _cublas_dim2_f32!
end

end # module

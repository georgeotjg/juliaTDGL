module TDGLGPUCUDAExt

using TDGLGPU
using CUDA
using CUDA.CUBLAS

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

function __init__()
    TDGLGPU._DIM2_F32_HOOK[] = _cublas_dim2_f32!
end

end # module

using LinearAlgebra: Adjoint, Transpose

"""
    timefirst(I)

The `nt × nf` (time-first) layout of the `nf × nt` dynamic spectrum `I`: the
parent of a lazy transpose, or else a transposed copy.
"""
timefirst(I::AbstractMatrix) = transpose_blocked(I)
timefirst(I::Union{Transpose{<:Real},Adjoint{<:Real}}) = parent(I)
timefirst(I::PermutedDimsArray{<:Real,2,(2, 1)}) = parent(I)

"""
    transpose_blocked(A)

A transposed copy of `A`, made tile by tile on `Threads.nthreads()` tasks.

Each tile of 64 rows by about 256 bytes' worth of columns is read into a small
contiguous buffer and written out from it, so every cache line of `A` and of
the result is touched once per tile. Writing straight from `A` instead touches
lines a power-of-two stride apart whenever `size(A)` is a power of two, which
all share a few L1 sets and evict each other.
"""
function transpose_blocked(A::AbstractMatrix{T}) where {T}
    m, n = size(A)
    B = Matrix{T}(undef, n, m)
    bi = 64
    bj = max(16, 256 ÷ sizeof(T))
    blocks = 1:bj:n
    ntasks = min(Threads.nthreads(), length(blocks))
    chunks = Iterators.partition(blocks, cld(length(blocks), max(1, ntasks)))
    @sync for chunk ∈ chunks
        Threads.@spawn transpose_tiles!(B, A, chunk, bi, bj)
    end
    B
end

function transpose_tiles!(B, A, j0s, bi, bj)
    m, n = size(A)
    i₁, j₁ = firstindex(A, 1) - 1, firstindex(A, 2) - 1
    buf = Matrix{eltype(A)}(undef, bj, bi)
    @inbounds for j0 ∈ j0s, i0 ∈ 1:bi:m
        ni = min(bi, m - i0 + 1)
        nj = min(bj, n - j0 + 1)
        for jj ∈ 1:nj
            @simd for ii ∈ 1:ni
                buf[jj, ii] = A[i₁+i0+ii-1, j₁+j0+jj-1]
            end
        end
        for ii ∈ 1:ni
            @simd for jj ∈ 1:nj
                B[j0+jj-1, i0+ii-1] = buf[jj, ii]
            end
        end
    end
    B
end

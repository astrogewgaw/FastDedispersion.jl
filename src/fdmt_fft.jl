#=
FDMT in the Fourier domain ("FDMT-FFT").

The same tree as the time-domain FDMT is run on the spectra of the channels'
time series, so each shift-and-add becomes a multiply-add with a phase ramp:

    out[k] = head[k] + tail[k] ⋅ exp(2πi k s / N),

the Fourier counterpart of `out[t] = head[t] + tail[t + s]`. Shifts need not be
integers here: with `fractional = true`, each merge uses a real-valued shift
that keeps the mean timing errors of the head and tail sub-bands aligned (see
`plan.jl`), i.e. band-limited (sinc) interpolation instead of rounding to whole
samples. This does not, in practice, reduce the spread of per-channel timing
errors: that is dominated by each sub-band's DM row being rounded to a
whole-sample delay (a tilt within the sub-band, which no per-merge shift can
undo). So `fractional` is off by default.

Each channel is transformed once at the start (with `1/N` folded in) and each
output row once at the end.

The merges here are complex multiply-adds over `N/2 + 1` bins instead of real
adds over `N` samples, so this engine is slower than the time-domain one. It is
the basis for delays that are not whole samples; it is not a speed-up.
=#

using FFTW: FFTW
using LinearAlgebra: mul!

"""
    FDMTFFTPlan(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ; fractional = false, T = Float32, mode = :roll, split = :pyfdmt, flags = FFTW.MEASURE)

Like [`FDMTPlan`](@ref), but for the Fourier-domain FDMT. By default the shifts
are the same whole samples as in the time-domain FDMT, and the result matches it
to within roundoff; `fractional = true` uses sub-sample shifts instead. With
`mode = :nowrap`, the time series are zero-padded to avoid wrapping around.
"""
struct FDMTFFTPlan{T<:AbstractFloat,F,B}
    tree::FDMTTree
    N::Int
    nbins::Int
    fractional::Bool
    bufs::NTuple{2,Matrix{Complex{T}}}
    W::Vector{Complex{T}}               # W[m+1] = exp(2πi m / N)
    fwd::F                              # rfft, length N
    bwd::B                              # unnormalised inverse rfft, length N
    rscratch::Vector{Vector{T}}         # one per chunk of work
    cscratch::Vector{Vector{Complex{T}}}
end

function FDMTFFTPlan(
    nf,
    nt,
    fₕ,
    fₗ,
    δt,
    dm₀,
    dmₙ;
    fractional::Bool = false,
    T::Type{<:AbstractFloat} = Float32,
    flags = FFTW.MEASURE,
    kw...,
)
    tree = FDMTTree(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ; kw...)
    N = if tree.mode === :roll
        nt
    else
        # Pad by the largest total delay across the band (plus a guard for the
        # mean timing errors of fractional shifts and their sinc tails), so
        # that nothing wraps back into the first `nt` samples.
        fftsize(nt + max(abs(tree.y₀), abs(tree.yₙ)) + 64)
    end
    nbins = N ÷ 2 + 1
    bufs = ntuple(b -> Matrix{Complex{T}}(undef, nbins, maximum(tree.ncols[b:2:end]; init = 0)), 2)
    W = [Complex{T}(cispi(2m / N)) for m = 0:N-1]
    nch = Threads.nthreads()
    rscratch = [Vector{T}(undef, N) for _ = 1:nch]
    cscratch = [Vector{Complex{T}}(undef, nbins) for _ = 1:nch]
    fwd = FFTW.plan_rfft(rscratch[1]; flags)
    bwd = FFTW.plan_brfft(cscratch[1], N; flags)
    FDMTFFTPlan(tree, N, nbins, fractional, bufs, W, fwd, bwd, rscratch, cscratch)
end

# Smallest even 7-smooth integer ≥ n.
function fftsize(n)
    m = nextprod((2, 3, 5, 7), n)
    while isodd(m)
        m = nextprod((2, 3, 5, 7), m + 1)
    end
    return m
end

ndms(p::FDMTFFTPlan) = ndms(p.tree)
dms(p::FDMTFFTPlan) = dms(p.tree)

Base.show(io::IO, p::FDMTFFTPlan{T}) where {T} = print(
    io,
    "FDMTFFTPlan{$T}($(p.tree.nf) channels × $(p.tree.nt) samples → $(ndms(p)) DMs, ",
    "N = $(p.N), fractional = $(p.fractional), mode = :$(p.tree.mode))",
)

function fdmt!(out::AbstractMatrix, p::FDMTFFTPlan, data::AbstractMatrix; timemajor::Bool = false)
    tr = p.tree
    size(data) == (tr.nf, tr.nt) ||
        throw(DimensionMismatch("data is $(size(data)), plan expects $((tr.nf, tr.nt))."))
    expected = timemajor ? (tr.nt, ndms(tr)) : (ndms(tr), tr.nt)
    size(out) == expected ||
        throw(DimensionMismatch("out is $(size(out)), expected $expected."))

    for l = 0:nlevels(tr)-1
        dst = p.bufs[l%2+1]
        src = p.bufs[(l+1)%2+1]
        init_level_fft!(dst, p, data, tr.inits[l+1])
        if p.fractional
            merge_level_frac!(dst, src, tr.merges[l+1], tr.fshifts[l+1], p.N)
        else
            merge_level_int!(dst, src, tr.merges[l+1], p.W)
        end
    end

    root = tr.nodes[1]
    buf = p.bufs[root.level%2+1]
    inverse!(out, p, buf, root, timemajor)
    return out
end

"""
    fastdd_fft(I, fₕ, fₗ, δt, dm₀, dmₙ; kw...)

Like [`fastdd`](@ref), but using the Fourier-domain FDMT. The keywords are
those of [`FDMTFFTPlan`](@ref).
"""
function fastdd_fft(I::AbstractMatrix, fₕ, fₗ, δt, dm₀, dmₙ; T = Float32, flags = FFTW.ESTIMATE, kw...)
    p = FDMTFFTPlan(size(I)..., fₕ, fₗ, δt, dm₀, dmₙ; T, flags, kw...)
    fdmt!(Matrix{T}(undef, ndms(p), size(I, 2)), p, I)
end

# Split `1:n` into one chunk per thread, and run `f(range, chunk)` on each.
# The chunk index selects per-chunk scratch space.
function tchunks(f, n::Integer, work::Integer)
    nch = (Threads.nthreads() == 1 || work < 1 << 16) ? 1 : min(Threads.nthreads(), n)
    if nch ≤ 1
        f(1:n, 1)
    else
        Threads.@threads for c = 1:nch
            f((c-1)*n÷nch+1:c*n÷nch, c)
        end
    end
    return nothing
end

function init_level_fft!(dst::Matrix{Complex{T}}, p::FDMTFFTPlan, data, ops) where {T}
    nt, N = p.tree.nt, p.N
    scale = T(1 / N)
    tchunks(length(ops), length(ops) * N) do range, c
        r, z = p.rscratch[c], p.cscratch[c]
        for i in range
            op = @inbounds ops[i]
            @inbounds for t = 1:nt
                r[t] = T(data[op.chan, t])
            end
            fill!(view(r, nt+1:N), zero(T))
            mul!(z, p.fwd, r)
            col = view(dst, :, op.out)
            @inbounds @simd for k in eachindex(z)
                col[k] = z[k] * scale
            end
        end
    end
end

# Whole-sample shifts: the phase of bin k is W[(k s mod N) + 1], exactly.
function merge_level_int!(dst, src, ops, W)
    nbins, N = size(dst, 1), length(W)
    tforeach(length(ops), length(ops) * nbins) do i
        op = @inbounds ops[i]
        o, h, tl = view(dst, :, op.out), view(src, :, op.head), view(src, :, op.tail)
        m = mod(op.shift, N)
        idx = 0
        @inbounds for k = 1:nbins
            o[k] = muladd(tl[k], W[idx+1], h[k])
            idx += m
            idx ≥ N && (idx -= N)
        end
    end
end

# Fractional shifts: phasors from a recurrence, re-anchored every `B` bins.
function merge_level_frac!(dst::Matrix{Complex{T}}, src, ops, shifts, N; B = 256) where {T}
    nbins = size(dst, 1)
    tforeach(length(ops), length(ops) * nbins) do i
        op = @inbounds ops[i]
        s = @inbounds shifts[i]
        o, h, tl = view(dst, :, op.out), view(src, :, op.head), view(src, :, op.tail)
        step = cispi(2s / N)
        for k₀ = 0:B:nbins-1
            ph = cispi(2 * rem(k₀ * s, N) / N)
            @inbounds for k = k₀+1:min(k₀ + B, nbins)
                o[k] = muladd(tl[k], Complex{T}(ph), h[k])
                ph *= step
            end
        end
    end
end

function inverse!(out, p::FDMTFFTPlan{T}, buf, root::Node, timemajor) where {T}
    nt = p.tree.nt
    nd = timemajor ? size(out, 2) : size(out, 1)
    tchunks(nd, nd * p.N) do range, c
        r, z = p.rscratch[c], p.cscratch[c]
        for d in range
            col = isleaf(root) ? root.col : root.col + d - 1
            copyto!(z, view(buf, :, col))   # c2r destroys its input
            mul!(r, p.bwd, z)
            if timemajor
                copyto!(view(out, :, d), 1, r, 1, nt)
            else
                @inbounds for t = 1:nt
                    out[d, t] = r[t]
                end
            end
        end
    end
end

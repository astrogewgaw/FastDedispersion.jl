#=
The FDMT engine: level-0 initialisation and tree merges, as dmt's CPU engine
(lib/cpu/fdmt_cpu_execute.cpp). The state of a level is one flat vector of
rows of `lengths[l]` samples, time contiguous; the root level is written
straight into the output.
=#

"""
    FDMT(plan::FDMTPlan; box_smearing = true, T = Float32)
    FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max_or_grid; box_smearing = true, mode = :valid, kw...)

An FDMT engine: the plan, its working buffers and, in `:valid` mode, the
history of the stream. Run it with [`dedisperse!`](@ref); restart a stream
with [`reset!`](@ref).

With `box_smearing` (the default), each channel contributes the mean of its
box of `|dt| + 1` samples (the arrival times from its upper to its lower
edge), using dmt's dyadic box-mean weights: a matched filter for the
smearing within a channel. Without it, each channel contributes the sample
at its upper edge only, so white input gives white output.

An engine is not safe to run from two tasks at once.
"""
struct FDMT{T<:AbstractFloat}
    plan::FDMTPlan
    box::Bool
    bufs::NTuple{2,Vector{T}}
    weights::Vector{T}    # weights[s + 1]: the box-mean weight of |dt| = s
    hist::Vector{T}       # tree history of the merges (valid mode)
    hist0::Matrix{T}      # last samples of each channel's input (valid mode)
    acc::Vector{Vector{T}}
end

function FDMT(plan::FDMTPlan; box_smearing::Bool = true, T::Type{<:AbstractFloat} = Float32)
    L = plan.niters
    bufs = ntuple(2) do b
        n = maximum((plan.lengths[l+1] * plan.ncols[l+1] for l = b-1:2:L-1); init = 0)
        zeros(T, n)
    end
    smax = maximum(g -> max(abs(first(g)), abs(last(g))), plan.grids[1])
    weights = [T(boxweight(s + 1)) for s = 0:smax]
    hist = zeros(T, plan.nhist)
    hist0 = zeros(T, plan.mode === :valid ? smax : 0, plan.nchans)
    acc = [zeros(T, plan.nsamps) for _ = 1:Threads.nthreads()]
    return FDMT{T}(plan, box_smearing, bufs, weights, hist, hist0, acc)
end

function FDMT(f_min, f_max, nchans::Integer, nsamps::Integer, tsamp, trials;
              box_smearing::Bool = true, T::Type{<:AbstractFloat} = Float32, kw...)
    return FDMT(FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, trials; kw...); box_smearing, T)
end

"""
    boxweight(L)

dmt's dyadic box-mean weight of a box of `L` samples: `round(2^b / L) / 2^b`,
with `b = ceil(log2(L)) + 2`.
"""
function boxweight(L::Integer)
    b = ndigits(L - 1; base = 2) + 2
    return Float32(((1 << b) + L ÷ 2) ÷ L) * Float32(2.0^-b)
end

dts(f::FDMT) = dts(f.plan)
dms(f::FDMT) = dms(f.plan)
ndms(f::FDMT) = ndms(f.plan)
output_nsamps(f::FDMT) = output_nsamps(f.plan)

Base.show(io::IO, f::FDMT{T}) where {T} =
    print(io, "FDMT{$T}($(f.plan), box_smearing = $(f.box))")

"""
    reset!(engine)

Clear the history of a `:valid`-mode stream, so that the next block starts a
new one.
"""
function reset!(f::FDMT)
    fill!(f.hist, 0)
    fill!(f.hist0, 0)
    return f
end

"""
    dedisperse!(out, engine, x) -> out

Run the FDMT on the block `x` (`nsamps × nchans`, time fastest, channel 1 the
lowest in frequency) and write the result to `out`
(`output_nsamps(engine) × ndms(engine)`). Output sample `t` of trial `d` is
referenced to the arrival time at `f_min`. In `:valid` mode, consecutive
calls process consecutive blocks of one stream.
"""
function dedisperse!(out::DenseMatrix{T}, f::FDMT{T}, x::AbstractMatrix{<:Real}) where {T}
    p = f.plan
    size(x) == (p.nsamps, p.nchans) ||
        throw(DimensionMismatch("x is $(size(x)), the plan expects $((p.nsamps, p.nchans))."))
    size(out) == (output_nsamps(p), ndms(p)) ||
        throw(DimensionMismatch("out is $(size(out)), expected $((output_nsamps(p), ndms(p)))."))

    init_level0!(f.bufs[1], f, x)
    for l = 1:p.niters
        src = f.bufs[(l-1)%2+1]
        dst = l == p.niters ? vec(out) : f.bufs[l%2+1]
        merge_level!(dst, src, f.hist, p.ops[l+1], p.lengths[l], p.lengths[l+1], Val(p.mode))
    end
    return out
end

"""
    dedisperse(engine, x) -> Matrix

The allocating form of [`dedisperse!`](@ref).
"""
function dedisperse(f::FDMT{T}, x::AbstractMatrix{<:Real}) where {T}
    return dedisperse!(Matrix{T}(undef, output_nsamps(f), ndms(f)), f, x)
end

# ---- level 0 ----

function init_level0!(buf::Vector{T}, f::FDMT{T}, x) where {T}
    p = f.plan
    n = p.nsamps
    nch = p.nchans
    serial = Threads.nthreads() == 1 || p.ncols[1] * n < 1 << 16
    nchunks = serial ? 1 : min(length(f.acc), nch)
    run = function (k)
        acc = f.acc[k]
        for c = (k-1)*nch÷nchunks+1:k*nch÷nchunks
            g = p.grids[1][c]
            base = (p.offsets[1][c] - 1) * n
            xc = view(x, :, c)
            hc = view(f.hist0, :, c)
            if f.box
                init_box!(buf, base, acc, xc, hc, g, f.weights, n, Val(p.mode))
            else
                init_shift!(buf, base, xc, hc, g, n, Val(p.mode))
            end
            p.mode === :valid && advance!(hc, xc)
        end
    end
    if nchunks == 1
        run(1)
    else
        Threads.@threads for k = 1:nchunks
            run(k)
        end
    end
end

# The input sample at index j < 1, before the block.
@inline before(_, hc, j, _, ::Val{:valid}) = @inbounds hc[end+j]
@inline before(xc, _, j, n, ::Val{:roll}) = @inbounds xc[j+n]

# Column (1-based) of trial `dt` in a channel's dense grid `g`, or 0.
@inline rowof(g, dt) = first(g) ≤ dt ≤ last(g) ? dt - first(g) + 1 : 0

# Box sums acc[i] = x[i] + x[i-1] + ... + x[i-s], extended one width at a
# time in that order (as dmt), each written as its box mean to the rows of
# +s and -s present in the grid.
function init_box!(buf::Vector{T}, base, acc, xc, hc, g, w, n, mode) where {T}
    d₁, d₂ = first(g), last(g)
    s_lo = d₁ ≥ 0 ? d₁ : d₂ ≥ 0 ? 0 : min(-d₁, -d₂)
    s_hi = max(abs(d₁), abs(d₂))
    @inbounds for i = 1:n
        acc[i] = T(xc[i])
    end
    for s = 0:s_hi
        if s > 0
            nb = min(s, n)
            if !(mode isa Val{:full})
                @inbounds for i = 1:nb
                    acc[i] += T(before(xc, hc, i - s, n, mode))
                end
            end
            @inbounds @simd for i = s+1:n
                acc[i] += T(xc[i-s])
            end
        end
        s < s_lo && continue
        ws = @inbounds w[s+1]
        r₊, r₋ = rowof(g, s), s == 0 ? 0 : rowof(g, -s)
        for r in (r₊, r₋)
            r == 0 && continue
            o = base + (r - 1) * n
            @inbounds @simd for i = 1:n
                buf[o+i] = acc[i] * ws
            end
        end
    end
end

# Without box smearing: each row is the input delayed by |dt| samples.
function init_shift!(buf::Vector{T}, base, xc, hc, g, n, mode) where {T}
    for (r, dt) in enumerate(g)
        s = abs(dt)
        o = base + (r - 1) * n
        nb = min(s, n)
        @inbounds for i = 1:nb
            buf[o+i] = mode isa Val{:full} ? zero(T) : T(before(xc, hc, i - s, n, mode))
        end
        @inbounds @simd for i = s+1:n
            buf[o+i] = T(xc[i-s])
        end
    end
end

# Shift the last `length(h)` samples of a stream by the new block `x`.
function advance!(h::AbstractVector, x::AbstractVector)
    H, n = length(h), length(x)
    H == 0 && return h
    if n ≥ H
        @inbounds for j = 1:H
            h[j] = x[n-H+j]
        end
    else
        copyto!(h, 1, h, n + 1, H - n)
        @inbounds for j = 1:n
            h[H-n+j] = x[j]
        end
    end
    return h
end

# ---- tree merges ----

function merge_level!(dst::AbstractVector{T}, src::Vector{T}, hist::Vector{T}, ops, nin, nout,
                      mode) where {T}
    tforeach(length(ops), length(ops) * nout) do i
        op = @inbounds ops[i]
        o = (op.out - 1) * nout
        r = (op.ref - 1) * nin
        if op.shifted == 0
            @inbounds @simd for k = 1:nin
                dst[o+k] = src[r+k]
            end
            @inbounds for k = nin+1:nout
                dst[o+k] = zero(T)
            end
        else
            s = (op.shifted - 1) * nin
            merge!(dst, o, src, r, s, Int(op.delay), hist, Int(op.hist), nin, nout, mode)
        end
    end
end

# out[k] = ref[k] + shifted[k - d] (k 0-based), zero outside the block, and the
# block extended by the shifted row's last d samples.
@inline function merge!(dst, o, src, r, s, d, _, _, nin, nout, ::Val{:full})
    @inbounds for k = 1:d
        dst[o+k] = src[r+k]
    end
    @inbounds @simd for k = d+1:nin
        dst[o+k] = src[r+k] + src[s+k-d]
    end
    nrest = min(d, nout - nin)
    @inbounds for k = nin+1:nin+nrest
        dst[o+k] = src[s+k-d]
    end
    @inbounds for k = nin+nrest+1:nout
        dst[o+k] = zero(eltype(dst))
    end
end

# Periodic: the shifted row wraps around.
@inline function merge!(dst, o, src, r, s, d, _, _, nin, _, ::Val{:roll})
    @inbounds for k = 1:d
        dst[o+k] = src[r+k] + src[s+nin-d+k]
    end
    @inbounds @simd for k = d+1:nin
        dst[o+k] = src[r+k] + src[s+k-d]
    end
end

# Streaming: samples before the block come from the history slice
# hist[h:h+d-1] (the shifted row's last d samples of the stream so far).
@inline function merge!(dst, o, src, r, s, d, hist, h, nin, _, ::Val{:valid})
    if d == 0
        @inbounds @simd for k = 1:nin
            dst[o+k] = src[r+k] + src[s+k]
        end
        return
    end
    nb = min(d, nin)
    hb = h - 1
    @inbounds for k = 1:nb
        dst[o+k] = src[r+k] + hist[hb+k]
    end
    @inbounds @simd for k = d+1:nin
        dst[o+k] = src[r+k] + src[s+k-d]
    end
    # Keep the shifted row's last d samples of the stream.
    if nin ≥ d
        @inbounds for j = 1:d
            hist[hb+j] = src[s+nin-d+j]
        end
    else
        copyto!(hist, h, hist, h + nin, d - nin)
        @inbounds for j = 1:nin
            hist[hb+d-nin+j] = src[s+j]
        end
    end
end

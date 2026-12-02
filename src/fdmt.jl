#=
The FDMT engine: level-0 initialisation and tree merges, as dmt's CPU engine
(lib/cpu/fdmt_cpu_execute.cpp, lib/cpu/fdmt_cpu.cpp). The state of a level is
one flat vector of rows, time contiguous; the root level is written straight
into the output.

Level fusion (dmt's `fuse_levels`): the bottom `F` levels are run one channel
group at a time (a node of level F and its subtree), in two per-task scratch
buffers small enough to stay in cache, instead of level by level over the
whole band, which streams every level through main memory. In `:valid` mode a
group is walked through the block in time tiles of 512 samples; in `:full`
and `:roll` modes it runs the whole block. The merges are the same, so the
output does not depend on `F`. Levels above F run level by level.

In `:valid` mode each merge keeps the last `delay` samples of its shifted row
in a ring (slot `τ mod delay` for stream time `τ`), so that a block or tile of
any length costs history traffic of at most its length.
=#

"""
    FDMT(plan::FDMTPlan; box_smearing = true, fuse = :auto, T = Float32)
    FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max_or_grid; box_smearing = true, mode = :valid, kw...)

An FDMT engine: the plan, its working buffers and, in `:valid` mode, the
history of the stream. Run it with [`dedisperse!`](@ref); restart a stream
with [`reset!`](@ref).

With `box_smearing` (the default), each channel contributes the mean of its
box of `|dt| + 1` samples (the arrival times from its upper to its lower
edge), using dmt's dyadic box-mean weights: a matched filter for the
smearing within a channel. Without it, each channel contributes the sample
at its upper edge only, so white input gives white output.

`fuse` is a performance parameter: how many levels at the bottom of the tree
run one channel group at a time in cache (0 for none). `:auto` picks the
depth from the plan and the number of threads, as dmt does. The output does
not depend on it.

An engine is not safe to run from two tasks at once.
"""
struct FDMT{T<:AbstractFloat}
    plan::FDMTPlan
    box::Bool
    fuse::Int                            # fused levels
    tile::Int                            # fused time tile (valid mode), else 0
    groups::Vector{Vector{UnitRange{Int}}} # groups[g][l + 1]: columns of group g at level l
    bufs::NTuple{2,Vector{T}}
    weights::Vector{T}                   # weights[s + 1]: the box-mean weight of |dt| = s
    hist::Vector{T}                      # rings of the merges (valid mode)
    hist0::Matrix{T}                     # last samples of each channel's input (valid mode)
    pos::Base.RefValue{Int}              # stream time of the next block (valid mode)
    acc::Vector{Vector{T}}               # per-task box sums
    scratch::Vector{NTuple{2,Vector{T}}} # per-task fused levels
end

function FDMT(plan::FDMTPlan; box_smearing::Bool = true, fuse::Union{Symbol,Integer} = :auto,
              T::Type{<:AbstractFloat} = Float32)
    p = plan
    L = p.niters
    F = fuse === :auto ? autofuse(p, Threads.nthreads()) :
        fuse isa Integer ? clamp(fuse, 0, L) : throw(ArgumentError("fuse must be :auto or an integer."))
    tile = p.mode === :valid && F > 0 ? min(FUSE_TILE, p.nsamps) : 0
    groups = F > 0 ? fusedgroups(p, F) : Vector{UnitRange{Int}}[]

    # Level-by-level buffers: level 0 only without fusion, then levels F..L-1.
    bufs = ntuple(2) do b
        n = maximum((p.lengths[l+1] * p.ncols[l+1] for l = F:L-1 if l % 2 == b - 1); init = 0)
        zeros(T, n)
    end
    smax = maximum(g -> max(abs(first(g)), abs(last(g))), p.grids[1])
    weights = [T(boxweight(s + 1)) for s = 0:smax]
    hist = zeros(T, p.nhist)
    hist0 = zeros(T, p.mode === :valid ? smax : 0, p.nchans)
    ntasks = Threads.nthreads()
    acc = [zeros(T, p.nsamps) for _ = 1:ntasks]
    nscratch = F > 0 ? fusedscratch(p, groups, F, tile) : 0
    scratch = [(zeros(T, nscratch), zeros(T, nscratch)) for _ = 1:(F > 0 ? ntasks : 0)]
    return FDMT{T}(p, box_smearing, F, tile, groups, bufs, weights, hist, hist0, Ref(0), acc,
                   scratch)
end

function FDMT(f_min, f_max, nchans::Integer, nsamps::Integer, tsamp, trials;
              box_smearing::Bool = true, fuse::Union{Symbol,Integer} = :auto,
              T::Type{<:AbstractFloat} = Float32, kw...)
    return FDMT(FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, trials; kw...); box_smearing, fuse, T)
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
    print(io, "FDMT{$T}($(f.plan), box_smearing = $(f.box), fuse = $(f.fuse))")

"""
    reset!(engine)

Clear the history of a `:valid`-mode stream, so that the next block starts a
new one.
"""
function reset!(f::FDMT)
    fill!(f.hist, 0)
    fill!(f.hist0, 0)
    f.pos[] = 0
    return f
end

# ---- fusion depth (dmt's FDMTCpuEngine::auto_fuse_levels) ----

const FUSE_TILE = 512
const FUSE_DEPTH_TILE = 256
const FUSE_TILE_BUDGET = 1792 << 10
const FUSE_BUDGET_TOTAL = 36 << 20
const FUSE_BUDGET_PER_THREAD = 8 << 20
const FUSE_GROUPS_PER_THREAD = 2

# The columns of each node of level F's subtree, per level 0..F.
function fusedgroups(p::FDMTPlan, F::Integer)
    groups = Vector{Vector{UnitRange{Int}}}(undef, length(p.tree[F+1]))
    for g in eachindex(groups)
        ranges = Vector{UnitRange{Int}}(undef, F + 1)
        lo = hi = g
        for l = F:-1:0
            last = p.offsets[l+1][hi] + length(p.grids[l+1][hi]) - 1
            ranges[l+1] = p.offsets[l+1][lo]:last
            l == 0 && break
            # Children of nodes lo:hi, which are contiguous at level l - 1.
            nl, nh = p.tree[l+1][lo], p.tree[l+1][hi]
            lo, hi = nl.tail, nh.head == 0 ? nh.tail : nh.head
        end
        groups[g] = ranges
    end
    return groups
end

# Samples of the largest fused level of any group (a scratch buffer).
function fusedscratch(p::FDMTPlan, groups, F, tile)
    n = 0
    for gr in groups, l = 0:F-1
        n = max(n, length(gr[l+1]) * (tile > 0 ? tile : p.lengths[l+1]))
    end
    return n
end

function autofuse(p::FDMTPlan, nthreads::Integer)
    L = p.niters
    best = 0
    if p.mode === :valid
        ming = FUSE_GROUPS_PER_THREAD * max(nthreads, 1)
        for f = 1:L
            groups = fusedgroups(p, f)
            # Mean per-group working set over a tile: two levels of rows and
            # the rings of the group's merges.
            total = 0.0
            for gr in groups
                rows = maximum(l -> length(gr[l+1]), 0:f-1)
                ring = 0
                for l = 1:f, k in gr[l+1]
                    ring += p.ops[l+1][k].delay
                end
                total += (2 * rows * FUSE_DEPTH_TILE + ring) * 4
            end
            total / length(groups) > FUSE_TILE_BUDGET && break
            f > 1 && length(groups) < ming && break
            best = f
        end
    else
        budget = max(FUSE_BUDGET_TOTAL ÷ max(nthreads, 1), FUSE_BUDGET_PER_THREAD)
        for f = 1:L
            2 * fusedscratch(p, fusedgroups(p, f), f, 0) * 4 > budget && break
            best = f
        end
    end
    return best
end

# ---- execution ----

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

    L, F = p.niters, f.fuse
    level(l) = l == L ? vec(out) : f.bufs[l%2+1]
    mode = Val(p.mode)
    if F == 0
        init_level0!(f.bufs[1], f, x, mode)
    else
        run_fused!(level(F), f, x, mode)
    end
    for l = F+1:L
        merge_level!(level(l), f.bufs[(l-1)%2+1], f.hist, p.ops[l+1], p.lengths[l],
                     p.lengths[l+1], f.pos[], mode)
    end
    if p.mode === :valid
        for c = 1:p.nchans
            advance!(view(f.hist0, :, c), view(x, :, c))
        end
        f.pos[] += p.nsamps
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

# Run `f(i, task)` for i in 1:n on all threads, handing out i dynamically; the
# task index selects per-task scratch.
function tdynamic(f, n::Integer, work::Integer)
    nt = Threads.nthreads()
    if nt == 1 || n ≤ 1 || work < 1 << 16
        for i = 1:n
            f(i, 1)
        end
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    Threads.@sync for task = 1:min(nt, n)
        Threads.@spawn begin
            while (i = Threads.atomic_add!(next, 1)) ≤ n
                f(i, task)
            end
        end
    end
    return nothing
end

# ---- level 0 ----

function init_level0!(buf::Vector{T}, f::FDMT{T}, x, mode) where {T}
    p = f.plan
    n = p.nsamps
    tdynamic(p.nchans, p.ncols[1] * n) do c, task
        base = (p.offsets[1][c] - 1) * n
        init_channel!(buf, base, n, f, x, c, 0, n, f.acc[task], mode)
    end
end

# The rows of channel c over block samples ts + (1:n), into rows of `stride`
# samples from `base` (0-based) on.
function init_channel!(buf, base, stride, f::FDMT, x, c, ts, n, acc, mode)
    p = f.plan
    xc = view(x, :, c)
    hc = view(f.hist0, :, c)
    g = p.grids[1][c]
    if f.box
        init_box!(buf, base, stride, acc, xc, hc, g, f.weights, ts, n, mode)
    else
        init_shift!(buf, base, stride, xc, hc, g, ts, n, mode)
    end
end

# The input sample at block index j < 1, before the block.
@inline before(_, hc, j, ::Val{:valid}) = @inbounds hc[end+j]
@inline before(xc, _, j, ::Val{:roll}) = @inbounds xc[j+length(xc)]

# Column (1-based) of trial `dt` in a channel's dense grid `g`, or 0.
@inline rowof(g, dt) = first(g) ≤ dt ≤ last(g) ? dt - first(g) + 1 : 0

# Box sums acc[i] = x[i] + x[i-1] + ... + x[i-s], extended one width at a
# time in that order (as dmt), each written as its box mean to the rows of
# +s and -s present in the grid.
function init_box!(buf::Vector{T}, base, stride, acc, xc, hc, g, w, ts, n, mode) where {T}
    d₁, d₂ = first(g), last(g)
    s_lo = d₁ ≥ 0 ? d₁ : d₂ ≥ 0 ? 0 : min(-d₁, -d₂)
    s_hi = max(abs(d₁), abs(d₂))
    @inbounds for i = 1:n
        acc[i] = T(xc[ts+i])
    end
    for s = 0:s_hi
        if s > 0
            # Samples i with ts + i - s < 1 lie before the block.
            nb = clamp(s - ts, 0, n)
            if !(mode isa Val{:full})
                @inbounds for i = 1:nb
                    acc[i] += T(before(xc, hc, ts + i - s, mode))
                end
            end
            @inbounds @simd for i = nb+1:n
                acc[i] += T(xc[ts+i-s])
            end
        end
        s < s_lo && continue
        ws = @inbounds w[s+1]
        r₊, r₋ = rowof(g, s), s == 0 ? 0 : rowof(g, -s)
        for r in (r₊, r₋)
            r == 0 && continue
            o = base + (r - 1) * stride
            @inbounds @simd for i = 1:n
                buf[o+i] = acc[i] * ws
            end
        end
    end
end

# Without box smearing: each row is the input delayed by |dt| samples.
function init_shift!(buf::Vector{T}, base, stride, xc, hc, g, ts, n, mode) where {T}
    for (r, dt) in enumerate(g)
        s = abs(dt)
        o = base + (r - 1) * stride
        nb = clamp(s - ts, 0, n)
        @inbounds for i = 1:nb
            buf[o+i] = mode isa Val{:full} ? zero(T) : T(before(xc, hc, ts + i - s, mode))
        end
        @inbounds @simd for i = nb+1:n
            buf[o+i] = T(xc[ts+i-s])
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

# ---- fused levels ----

# Levels 0..F of every group, written to the level-F buffer `top`.
function run_fused!(top, f::FDMT{T}, x, mode) where {T}
    p, F = f.plan, f.fuse
    tile = f.tile
    tdynamic(length(f.groups), p.ncols[1] * p.nsamps) do g, task
        gr = f.groups[g]
        a, b = f.scratch[task]
        acc = f.acc[task]
        chans = p.tree[F+1][g].c₁:p.tree[F+1][g].c₂
        if tile == 0
            fused_group!(top, a, b, acc, f, x, gr, chans, 0, p.nsamps, mode)
        else
            for ts = 0:tile:p.nsamps-1
                fused_group!(top, a, b, acc, f, x, gr, chans, ts, min(tile, p.nsamps - ts), mode)
            end
        end
    end
end

# One group over block samples ts + (1:n): level 0 into `cur`, each level
# into the other scratch buffer, level F into `top`.
function fused_group!(top, cur, nxt, acc, f::FDMT, x, gr, chans, ts, n, mode)
    p, F = f.plan, f.fuse
    tiled = f.tile > 0
    len(l) = tiled ? n : p.lengths[l+1]    # row length of level l in scratch
    c0 = first(gr[1])
    for c in chans
        init_channel!(cur, (p.offsets[1][c] - c0) * len(0), len(0), f, x, c, ts, n, acc, mode)
    end
    for l = 1:F
        last = l == F
        inbase = first(gr[l])
        nin, nout = len(l - 1), len(l)
        ops = p.ops[l+1]
        dst = last ? top : nxt
        # Level F goes to its buffer: rows of lengths[F + 1], at sample ts.
        ostride = last ? p.lengths[l+1] : nout
        obase = last ? 0 : first(gr[l+1])
        ooff = last && tiled ? ts : 0
        for k in gr[l+1]
            op = @inbounds ops[k]
            o = (op.out - obase - (last ? 1 : 0)) * ostride + ooff
            r = (op.ref - inbase) * nin
            if op.shifted == 0
                copyop!(dst, o, cur, r, nin, last && tiled ? n : nout)
            else
                s = (op.shifted - inbase) * nin
                args = (dst, o, cur, r, s, Int(op.delay), f.hist, Int(op.hist), nin,
                        last && tiled ? n : nout, f.pos[] + ts, mode)
                last ? merge!(args..., Val(true)) : merge!(args..., Val(false))
            end
        end
        cur, nxt = nxt, cur
    end
end

# ---- tree merges ----

function merge_level!(dst::AbstractVector{T}, src::Vector{T}, hist::Vector{T}, ops, nin, nout,
                      pos, mode) where {T}
    tforeach(length(ops), length(ops) * nout) do i
        op = @inbounds ops[i]
        o = (op.out - 1) * nout
        r = (op.ref - 1) * nin
        if op.shifted == 0
            copyop!(dst, o, src, r, nin, nout)
        else
            s = (op.shifted - 1) * nin
            merge!(dst, o, src, r, s, Int(op.delay), hist, Int(op.hist), nin, nout, pos, mode,
                   Val(true))
        end
    end
end

# out = ref, zero-extended.
@inline function copyop!(dst, o, src, r, nin, nout)
    @inbounds @simd for k = 1:nin
        dst[o+k] = src[r+k]
    end
    @inbounds for k = nin+1:nout
        dst[o+k] = zero(eltype(dst))
    end
end

# out[k] = ref[k] + shifted[k - d] (k 0-based), zero outside the block, and the
# block extended by the shifted row's last d samples.
@inline function merge!(dst, o, src, r, s, d, _, _, nin, nout, _, ::Val{:full}, st)
    @inbounds for k = 1:d
        dst[o+k] = src[r+k]
    end
    addrange!(dst, o + d, src, r + d, s, nin - d, st)
    nrest = min(d, nout - nin)
    @inbounds for k = nin+1:nin+nrest
        dst[o+k] = src[s+k-d]
    end
    @inbounds for k = nin+nrest+1:nout
        dst[o+k] = zero(eltype(dst))
    end
end

# Periodic: the shifted row wraps around.
@inline function merge!(dst, o, src, r, s, d, _, _, nin, _, _, ::Val{:roll}, st)
    @inbounds for k = 1:d
        dst[o+k] = src[r+k] + src[s+nin-d+k]
    end
    addrange!(dst, o + d, src, r + d, s, nin - d, st)
end

# Streaming: samples before these `n` come from the ring hist[h:h+d-1], where
# the shifted row's sample of stream time τ lives in slot τ mod d; `pos` is
# the stream time of the first sample.
@inline function merge!(dst, o, src, r, s, d, hist, h, n, _, pos, ::Val{:valid}, st)
    if d == 0
        addrange!(dst, o, src, r, s, n, st)
        return
    end
    hb = h - 1
    slot = pos % d
    if n ≤ d
        # Every output reads its slot, which then takes this sample: two
        # contiguous runs of slots (before and after the ring wraps).
        m = min(n, d - slot)
        ringswap!(dst, o, src, r, s, hist, hb + slot, 0, m)
        ringswap!(dst, o, src, r, s, hist, hb - m, m, n)
        return
    end
    m = d - slot
    @inbounds @simd for k = 1:m
        dst[o+k] = src[r+k] + hist[hb+slot+k]
    end
    @inbounds @simd for k = m+1:d
        dst[o+k] = src[r+k] + hist[hb+k-m]
    end
    addrange!(dst, o + d, src, r + d, s, n - d, st)
    # Keep the last d samples, from stream time pos + n - d on.
    slot = (pos + n - d) % d
    m = d - slot
    @inbounds @simd for k = 1:m
        hist[hb+slot+k] = src[s+n-d+k]
    end
    @inbounds @simd for k = m+1:d
        hist[hb+k-m] = src[s+n-d+k]
    end
end

# Outputs k in k₀+1:k₁ read ring slot hb + k and store the shifted sample there.
@inline function ringswap!(dst, o, src, r, s, hist, hb, k₀, k₁)
    @inbounds @simd for k = k₀+1:k₁
        hk = hist[hb+k]
        hist[hb+k] = src[s+k]
        dst[o+k] = src[r+k] + hk
    end
end

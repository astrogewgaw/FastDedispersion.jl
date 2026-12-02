#=
FDMT in the Fourier domain (FDMT-FFT), as dmt's FDMTFFT (Zackay & Ofek's
Algorithm 2; lib/fdmt_fft*.cpp, lib/dmt/fdmt_fft_common.hpp). The tree and
its trials are those of the FDMTPlan; each merge becomes

    out[k] = ref[k] + shifted[k] ⋅ exp(-2πi k s / N),

the Fourier counterpart of `out[t] = ref[t] + shifted[t - s]`.

With fractional delays (the default, as in dmt), the shift `s` of a merge of
a positive trial is real-valued: every node tracks, over its channels, the
mean path shift and the mean g-distance (g = 1/f²) to its lower edge, and
the merge aligns the mean timing errors of its two children at the node's
DM (band-limited, i.e. periodic sinc, interpolation). Such shifts need a
guard of 64 samples of context on both sides, so in `:valid` mode the output
lags the input by that guard. With integer delays the shifts are the
time-domain FDMT's, and so is the result (up to rounding).

Level 0 is each channel's spectrum times a window: `W^(s k)` (a delay of `s`
samples), or with box smearing the box sum `Σ_{u ≤ s} W^(u k)` times the box
mean weight; `1/N` is folded in.

Every frequency bin runs the same tree independently, so (as dmt's CPU
engine) the spectrum is cut into tiles of 16 bins, and the whole tree runs
one tile at a time in per-task buffers that stay in cache:

  1. each channel is transformed once, and its spectrum scattered tile-major
     in split layout (16 real parts, then 16 imaginary parts);
  2. per tile, level 0 and every merge, out of two scratch buffers; the root
     rows go to the output spectra;
  3. each DM row is transformed back.

The phasors of a tile, W^(s (k0 + j)) = W^(s k0) W^(s j), come from the exact
twiddle table W^m times a small table W^(s j), j < 16. With fractional
shifts each merge has its own table, and its anchor W^(s k0) is computed
exactly at the first tile of a task and stepped by W^(16 s) after that.
=#

using FFTW: FFTW
using LinearAlgebra: mul!

const GUARD = 64

"""
    FDMTFFT(plan::FDMTPlan; box_smearing = true, fractional = true, T = Float32, flags = FFTW.MEASURE)
    FDMTFFT(f_min, f_max, nchans, nsamps, tsamp, dt_max_or_grid; box_smearing = true, fractional = true, mode = :valid, kw...)

An FDMT engine that runs the tree in the Fourier domain, as dmt's FDMTFFT.
Use it as an [`FDMT`](@ref): [`dedisperse!`](@ref), [`reset!`](@ref).

With `fractional` (the default) each merge delays its higher-frequency child
by a real-valued shift (band-limited interpolation), instead of the
time-domain FDMT's rounded one. In `:valid` mode the output then lags the
input by [`output_latency`](@ref) (64) samples, so that the newest samples of
a block serve as look-ahead. With `fractional = false`, the result equals
that of [`FDMT`](@ref) up to rounding.

The FFT length depends on the mode: the block itself for `:roll`; the block
and the history (`:valid`) or the delay support (`:full`) otherwise.

`flags` are FFTW's planner flags. The default, `FFTW.MEASURE`, takes a few
seconds per transform length to plan (once per session) and gives faster
transforms; pass `FFTW.ESTIMATE` to build engines quickly.
"""
const TILE = 16
const BATCH = 16   # rows per batched FFT

# Per-task scratch of the tile loop.
struct TileWork{T}
    a::Vector{T}               # tile-wide level buffers: rows of 2 TILE (re, im)
    b::Vector{T}
    s0::Vector{T}              # a group's level slices (depth-first lower levels)
    s1::Vector{T}
    q::Vector{T}               # integer-shift phasors W^(s (k0 + j)) of this tile
    w0::Vector{T}              # level-0 windows of this tile, by |dt|
    p::Vector{T}               # the phasors of one merge (level 1, fractional)
    qd::Vector{ComplexF64}     # q in double precision
    anchor::Vector{ComplexF64} # W^(s k0) of every merge (fractional)
end

struct FDMTFFT{T<:AbstractFloat,F,B}
    plan::FDMTPlan
    box::Bool
    fractional::Bool
    n::Int                            # FFT length (of a segment)
    nbins::Int
    ntiles::Int
    overlap::Int                      # input history (valid mode)
    latency::Int
    nseg::Int                         # overlap-save segments per block
    hop::Int                          # output samples per segment
    skip::Int                         # transform sample of a segment's first output, minus 1
    zeros::Int                        # zeros before the history in the virtual input
    shifts::Vector{Float64}           # merge shifts, all levels (index opbase[l] + i)
    opbase::Vector{Int}
    qmax::Int                         # largest integer shift with a phasor table row
    s0max::Int                        # largest level-0 |dt|
    twiddle::Vector{ComplexF64}       # W^m = exp(-2πi m / N)
    rtab::Vector{ComplexF64}          # W^(s j), s ≤ qmax, j < TILE
    frtab::Vector{T}                  # W^(shift j) of every merge, split (fractional)
    frstep::Vector{ComplexF64}        # W^(TILE shift) of every merge (fractional)
    spectra::Vector{T}                # [tile][channel][re, im]
    aligned::Bool                     # spectra 64-byte aligned (for streaming stores)
    outspec::Matrix{Complex{T}}       # nbins × ndms, padded to whole batches
    l0chan::Vector{Int}               # channel of each level-0 column
    l0shift::Vector{Int}              # |dt| of each level-0 column
    fuse::Int                         # levels 1..fuse run depth-first per group
    groups::Vector{Vector{UnitRange{Int}}} # groups[g][l + 1]: columns of group g at level l
    hist::Matrix{T}                   # last `overlap` samples of each channel
    fwd::F
    bwd::B
    rscratch::Vector{Matrix{T}}          # a batch of BATCH rows per task
    cscratch::Vector{Matrix{Complex{T}}}
    work::Vector{TileWork{T}}
end

function FDMTFFT(plan::FDMTPlan; box_smearing::Bool = true, fractional::Bool = true,
                 T::Type{<:AbstractFloat} = Float32, flags = FFTW.MEASURE)
    p = plan
    levelshifts, fsupport = mergeshifts(p, box_smearing, fractional)
    n, nseg, hop, skip, nzeros, overlap, latency = geometry(p, fractional, fsupport)
    nbins = n ÷ 2 + 1
    ntiles = cld(nbins, TILE)
    opbase = cumsum([0; length.(levelshifts)[1:end-1]])
    shifts = reduce(vcat, levelshifts)

    twiddle = [cispi(-2m / n) for m = 0:n-1]
    s0max = maximum(g -> max(abs(first(g)), abs(last(g))), p.grids[1])
    maxdelay = maximum(op -> Int(op.delay), Iterators.flatten(p.ops); init = 0)
    qmax = fractional ? s0max : max(s0max, maxdelay)
    rtab = [twiddle[mod(s * j, n)+1] for j = 0:TILE-1, s = 0:qmax] |> vec
    frtab = T[]
    if fractional
        for sh in shifts
            c = [cispi(-2 * rem(sh * j, n) / n) for j = 0:TILE-1]
            append!(frtab, T.(real.(c)), T.(imag.(c)))
        end
    end
    frstep = fractional ? [cispi(-2 * rem(TILE * sh, n) / n) for sh in shifts] : ComplexF64[]

    fuse, groups, slice, upper = fftgroups(p)
    nt = Threads.nthreads()
    work = [TileWork{T}(zeros(T, 2TILE * upper), zeros(T, 2TILE * upper),
                        zeros(T, 2TILE * slice), zeros(T, 2TILE * slice),
                        zeros(T, 2TILE * (qmax + 1)), zeros(T, 2TILE * (s0max + 1)), zeros(T, 2TILE),
                        zeros(ComplexF64, TILE * (qmax + 1)),
                        zeros(ComplexF64, fractional ? length(shifts) : 0)) for _ = 1:nt]
    spectra = zeros(T, 2TILE * p.nchans * ntiles)
    aligned = UInt(pointer(spectra)) % 64 == 0
    # The inverse runs in place on whole batches of columns, which keeps each
    # batch aligned as FFTW's plan expects.
    outspec = zeros(Complex{T}, nbins, cld(ndms(p), BATCH) * BATCH)
    l0chan = reduce(vcat, [fill(c, length(g)) for (c, g) in enumerate(p.grids[1])])
    l0shift = reduce(vcat, [abs.(g) for g in p.grids[1]])
    rscratch = [zeros(T, n, BATCH) for _ = 1:nt]
    cscratch = [zeros(Complex{T}, nbins, BATCH) for _ = 1:nt]
    fwd = FFTW.plan_rfft(rscratch[1], 1; flags, num_threads = 1)
    bwd = FFTW.plan_brfft(cscratch[1], n, 1; flags, num_threads = 1)
    hist = zeros(T, overlap, p.nchans)
    return FDMTFFT(p, box_smearing, fractional, n, nbins, ntiles, overlap, latency, nseg, hop,
                   skip, nzeros, shifts, opbase, qmax, s0max, twiddle, rtab, frtab, frstep, spectra,
                   aligned,
                   outspec, l0chan, l0shift, fuse, groups, hist, fwd, bwd, rscratch, cscratch, work)
end

function FDMTFFT(f_min, f_max, nchans::Integer, nsamps::Integer, tsamp, trials;
                 box_smearing::Bool = true, fractional::Bool = true,
                 T::Type{<:AbstractFloat} = Float32, flags = FFTW.MEASURE, kw...)
    plan = FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, trials; kw...)
    return FDMTFFT(plan; box_smearing, fractional, T, flags)
end

# The transform geometry of each mode (dmt's `make_geometry`), and its
# overlap-save segments: the FFT length, the segments, the hop, the skip, the
# zeros before the history, the history and the output latency.
function geometry(p::FDMTPlan, fractional::Bool, fsupport)
    nsamps, nout = p.nsamps, output_nsamps(p)
    reach = max(abs(first(dts(p))), abs(last(dts(p))))
    guard = fractional ? GUARD : 0
    if !fractional || p.mode === :roll
        support = intsupport(p)
        overlap = skip = p.mode === :valid ? reach : 0
        latency = 0
        nsingle = p.mode === :roll ? nsamps :
                  p.mode === :valid ? fftsize(nsamps + max(overlap, support)) :
                  fftsize(max(nsamps + support, nout))
        guard = 0
    else
        support = ceil(Int, fsupport) + GUARD
        overlap = p.mode === :valid ? max(reach, support) + GUARD : 0
        latency = p.mode === :valid ? GUARD : 0
        skip = overlap - latency
        nsingle = p.mode === :valid ? fftsize(nsamps + overlap) :
                  fftsize(max(nsamps + support, nout + GUARD))
    end
    # Long blocks are transformed in overlap-save segments, chosen as dmt does.
    if p.mode === :roll
        return nsingle, 1, nout, skip, 0, overlap, latency
    end
    seg = segments(nsingle, skip, support, guard, nout, sum(p.ncols), p.nchans, ndms(p))
    return seg..., overlap, latency
end

# Depth-first lower levels (dmt's FDMTFFT `build_groups`): levels 1..F run one
# level-F sub-band at a time through scratch that stays in L1 (at most
# MAX_SLICE rows per level of a group); of the depths allowed, the one with
# the smallest tile-wide levels F..L. Returns F, the groups, the largest
# group slice and the largest tile-wide level.
const MAX_SLICE = 2048 ÷ TILE

function fftgroups(p::FDMTPlan)
    slice(f) = maximum(gr -> maximum(l -> length(gr[l+1]), 1:f-1; init = 0), fusedgroups(p, f))
    best, upper = 1, typemax(Int)
    for f = 1:p.niters
        f > 1 && slice(f) > MAX_SLICE && break
        u = maximum(p.ncols[f+1:end])
        if u < upper
            best, upper = f, u
        end
    end
    return best, fusedgroups(p, best), max(slice(best), 1), upper
end

# Smallest even 7-smooth integer ≥ n (dmt's `next_fft_size`).
function fftsize(n::Integer)
    m = max(1, cld(n, 2))
    while nextprod((2, 3, 5, 7), m) != m
        m += 1
    end
    return 2m
end

# FFTW's estimated cost of a real-to-complex transform of length n, per
# n log2(n) (dmt's `r2c_cost_per_nlogn`).
function r2ccost(n::Integer)
    p = FFTW.plan_rfft(Vector{Float32}(undef, n); flags = FFTW.ESTIMATE, num_threads = 1)
    c = ccall((:fftwf_estimate_cost, FFTW.libfftw3f), Float64, (Ptr{Cvoid},), p.plan)
    return c / (n * log2(n))
end

function radixpenalty(n::Integer)
    q = 1.0
    for f in (3, 5, 7)
        while n % f == 0
            n ÷= f
            q *= f == 3 ? 1.03 : 1.1
        end
    end
    return q
end

# Overlap-save segments (dmt's `choose_segments`): segment only when a
# rough model of FFT and tree work predicts a clear gain. Returns the
# transform length, the number of segments, the hop, the skip and the zeros
# before the history.
function segments(nsingle, skip, support, guard, nout, nodes, nchans, ndms)
    discard = max(skip, support)
    tree = 1.5 * 0.33 * nodes / (nchans + ndms)
    model(n, nseg, c) = nseg * n * (log2(n) * c + tree)
    nmin = fftsize(2 * (discard + guard) + 2)
    cands = NTuple{3,Any}[]
    n = max(fftsize(2048), nmin)
    while n < nsingle
        hop = n - discard - guard
        nseg = cld(nout, hop)
        nseg < 2 && break
        push!(cands, (n, nseg, model(n, nseg, 0.33 * radixpenalty(n))))
        n = fftsize(n + 1)
    end
    sort!(cands; by = last)
    best = model(nsingle, 1, r2ccost(nsingle))
    chosen = (nsingle, 1, nout, skip, 0)
    for (n, nseg, _) in first(cands, 8)
        c = model(n, nseg, r2ccost(n))
        if c < 0.9 * best
            best = c
            chosen = (n, nseg, n - discard - guard, discard, discard - skip)
        end
    end
    return chosen
end

dts(f::FDMTFFT) = dts(f.plan)
dms(f::FDMTFFT) = dms(f.plan)
ndms(f::FDMTFFT) = ndms(f.plan)
output_nsamps(f::FDMTFFT) = output_nsamps(f.plan)

"""
    output_latency(engine)

How many samples the output of a `:valid`-mode stream lags its input: output
sample `t` of a block refers to the stream's sample `t - latency` of that
block. Non-zero only for [`FDMTFFT`](@ref) with fractional delays.
"""
output_latency(f::FDMTFFT) = f.latency
output_latency(::FDMT) = 0

Base.show(io::IO, f::FDMTFFT{T}) where {T} = print(
    io, "FDMTFFT{$T}($(f.plan), N = $(f.n), box_smearing = $(f.box), ",
    "fractional = $(f.fractional))")

function reset!(f::FDMTFFT)
    fill!(f.hist, 0)
    return f
end

# The longest total shift of any channel with integer delays (dmt's
# `compute_fft_support`).
function intsupport(p::FDMTPlan)
    span = Int[]
    for g in p.grids[1]
        append!(span, abs.(g))
    end
    for l = 1:p.niters
        next = Vector{Int}(undef, p.ncols[l+1])
        for op in p.ops[l+1]
            next[op.out] = op.shifted == 0 ? span[op.ref] : max(span[op.ref], op.delay + span[op.shifted])
        end
        span = next
    end
    return maximum(span)
end

# Merge shifts per level and op, and the longest total shift (dmt's
# `fractional_delays`). Without fractional delays these are the integer delays.
function mergeshifts(p::FDMTPlan, box::Bool, fractional::Bool)
    shifts = [Float64.(getfield.(ops, :delay)) for ops in p.ops]
    fractional || return shifts, 0.0
    g(f) = 1 / (Float64(f) * Float64(f))
    # Per column: number of channels, mean path shift, mean g-distance to the
    # node's lower edge, and the longest path shift.
    n, s, k, span = Float64[], Float64[], Float64[], Float64[]
    for (c, gr) in enumerate(p.grids[1])
        f0, f1 = p.edges[1][c]
        w = g(f0) - g(f1)
        for dt in gr
            d = abs(dt)
            push!(n, 1.0)
            push!(s, box ? 0.5d : Float64(d))
            push!(k, box ? 0.5w : w)
            push!(span, d)
        end
    end
    for l = 1:p.niters
        m = p.ncols[l+1]
        n′, s′, k′, span′ = zeros(m), zeros(m), zeros(m), zeros(m)
        i = 0
        for (j, node) in enumerate(p.tree[l+1])
            fs, fe = p.edges[l+1][j]
            for dt in p.grids[l+1][j]
                i += 1
                op = p.ops[l+1][i]
                o, t = op.out, op.ref
                if op.shifted == 0
                    n′[o], s′[o], k′[o], span′[o] = n[t], s[t], k[t], span[t]
                    continue
                end
                h = op.shifted
                shift, dk = Float64(op.delay), 0.0
                if dt > 0
                    fmid = p.edges[l][node.tail][2]
                    dmg = dt / (g(fs) - g(fe))
                    dk = g(fs) - g(fmid)
                    et = s[t] - k[t] * dmg
                    eh = s[h] - k[h] * dmg
                    shift = max(0.0, dk * dmg + et - eh)
                end
                shifts[l+1][i] = shift
                nn = n[t] + n[h]
                n′[o] = nn
                s′[o] = (n[t] * s[t] + n[h] * (s[h] + shift)) / nn
                k′[o] = (n[t] * k[t] + n[h] * (k[h] + dk)) / nn
                span′[o] = max(span[t], shift + span[h])
            end
        end
        n, s, k, span = n′, s′, k′, span′
    end
    return shifts, maximum(span)
end

function dedisperse!(out::DenseMatrix{T}, f::FDMTFFT{T}, x::AbstractMatrix{<:Real}) where {T}
    p = f.plan
    size(x) == (p.nsamps, p.nchans) ||
        throw(DimensionMismatch("x is $(size(x)), the plan expects $((p.nsamps, p.nchans))."))
    size(out) == (output_nsamps(p), ndms(p)) ||
        throw(DimensionMismatch("out is $(size(out)), expected $((output_nsamps(p), ndms(p)))."))

    for seg = 0:f.nseg-1
        fft_forward!(f, x, seg * f.hop)
        tchunks(f.ntiles, f.ntiles * p.ncols[end] * TILE) do range, task
            run_tiles!(f, f.work[task], range)
        end
        fft_inverse!(out, f, seg * f.hop)
    end
    # The history is the last `overlap` samples of [history | block].
    if f.overlap > 0
        ns, ov = p.nsamps, f.overlap
        for c = 1:p.nchans
            h = view(f.hist, :, c)
            if ns ≥ ov
                copyto!(h, view(x, ns-ov+1:ns, c))
            else
                copyto!(h, 1, h, ns + 1, ov - ns)
                copyto!(h, ov - ns + 1, view(x, :, c), 1, ns)
            end
        end
    end
    return out
end

function dedisperse(f::FDMTFFT{T}, x::AbstractMatrix{<:Real}) where {T}
    return dedisperse!(Matrix{T}(undef, output_nsamps(f), ndms(f)), f, x)
end

# Split 1:n into one chunk per thread, and run f(range, chunk).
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

# Each channel's segment of v = [zeros | history | block | zeros] (from
# sample p0 on), transformed BATCH channels at a time and scattered into the
# tile-major spectra (a batch fills a contiguous run of each tile).
function fft_forward!(f::FDMTFFT{T}, x, p0) where {T}
    p = f.plan
    n, nb, ov, ns, z₀, nch = f.n, f.nbins, f.overlap, p.nsamps, f.zeros, p.nchans
    nbatch = cld(nch, BATCH)
    tchunks(nbatch, nch * n) do range, task
        r, z = f.rscratch[task], f.cscratch[task]
        spec = f.spectra
        for bt in range
            c₁ = (bt - 1) * BATCH + 1
            cs = c₁:min(c₁ + BATCH - 1, nch)
            fill!(r, zero(T))
            for (b, c) in enumerate(cs)
                # v[i] (0-based): history at z₀ + (0:ov-1), block at z₀ + ov + (0:ns-1).
                @inbounds for i = max(z₀, p0):min(z₀ + ov, p0 + n)-1
                    r[i-p0+1, b] = f.hist[i-z₀+1, c]
                end
                @inbounds for i = max(z₀ + ov, p0):min(z₀ + ov + ns, p0 + n)-1
                    r[i-p0+1, b] = x[i-z₀-ov+1, c]
                end
            end
            mul!(z, f.fwd, r)
            # Whole tiles are streamed to the spectra; the last, partial one
            # is copied.
            nfull = nb ÷ TILE
            @inbounds for t = 1:f.ntiles
                k0 = (t - 1) * TILE
                nk = min(TILE, nb - k0)
                for (b, c) in enumerate(cs)
                    base = ((t - 1) * nch + (c - 1)) * 2TILE
                    if t ≤ nfull && T === Float32 && f.aligned
                        tile_splitnt!(spec, base, z, k0 + 1, b)
                        continue
                    end
                    for j = 1:nk
                        zk = z[k0+j, b]
                        spec[base+j] = real(zk)
                        spec[base+TILE+j] = imag(zk)
                    end
                end
            end
            streamfence()
        end
    end
end

# The whole tree, one tile of TILE bins at a time, for tiles `range`.
function run_tiles!(f::FDMTFFT{T}, w::TileWork{T}, range) where {T}
    isempty(range) && return
    p = f.plan
    n, nch = f.n, p.nchans
    if f.fractional
        # Anchors W^(shift k0) at the first tile, exact; stepped after that.
        k0 = (first(range) - 1) * TILE
        @inbounds for i in eachindex(f.shifts)
            w.anchor[i] = cispi(-2 * rem(f.shifts[i] * k0, n) / n)
        end
    end
    for t in range
        k0 = (t - 1) * TILE
        tile_tables!(f, w, k0)
        spec = f.spectra
        sbase = (t - 1) * nch * 2TILE
        # Levels 1..F depth-first, one group at a time in L1-sized slices;
        # level F lands in the tile-wide buffer.
        upper = w.a
        for gr in f.groups
            prev, cur = w.s0, w.s1
            for l = 1:f.fuse
                last = l == f.fuse
                dst, dbase = last ? (upper, 1) : (cur, first(gr[l+1]))
                if l == 1
                    tile_level1!(f, w, gr[2], dst, dbase, spec, sbase)
                else
                    tile_merges!(f, w, l, gr[l+1], dst, dbase, prev, first(gr[l]))
                end
                prev, cur = cur, prev
            end
        end
        # Levels F+1..L tile-wide.
        cur, nxt = w.a, w.b
        for l = f.fuse+1:p.niters
            tile_merges!(f, w, l, 1:p.ncols[l+1], nxt, 1, cur, 1)
            cur, nxt = nxt, cur
        end
        # Root rows to the output spectra.
        nk = min(TILE, f.nbins - k0)
        @inbounds for d = 1:ndms(p)
            b = (d - 1) * 2TILE
            for j = 1:nk
                f.outspec[k0+j, d] = Complex{T}(cur[b+j], cur[b+TILE+j])
            end
        end
        if f.fractional
            @inbounds for i in eachindex(f.shifts)
                w.anchor[i] *= f.frstep[i]
            end
        end
    end
end

# The integer-shift phasors W^(s (k0 + j)) and the level-0 windows of a tile.
function tile_tables!(f::FDMTFFT{T}, w::TileWork{T}, k0) where {T}
    n = f.n
    m, step = 0, mod(k0, n)
    @inbounds for s = 0:f.qmax
        tw = f.twiddle[m+1]
        for j = 1:TILE
            c = tw * f.rtab[s*TILE+j]
            w.qd[s*TILE+j] = c
            w.q[s*2TILE+j] = real(c)
            w.q[s*2TILE+TILE+j] = imag(c)
        end
        m += step
        m ≥ n && (m -= n)
    end
    norm = 1 / n
    @inbounds for j = 1:TILE
        acc = zero(ComplexF64)
        for s = 0:f.s0max
            qs = w.qd[s*TILE+j]
            c = if f.box
                acc += qs
                acc * (norm * boxweight(s + 1))
            else
                qs * norm
            end
            w.w0[s*2TILE+j] = real(c)
            w.w0[s*2TILE+TILE+j] = imag(c)
        end
    end
end

# The level-1 merges `cols` of a tile into `dst` (column c at row c - dbase),
# their level-0 inputs formed from the channel spectra and windows.
function tile_level1!(f::FDMTFFT{T}, w::TileWork{T}, cols, dst, dbase, spec, specbase) where {T}
    ops = f.plan.ops[2]
    base = f.opbase[2]
    @inbounds for i in cols
        op = ops[i]
        o = (op.out - dbase) * 2TILE
        xr = specbase + (f.l0chan[op.ref] - 1) * 2TILE
        wr = f.l0shift[op.ref] * 2TILE
        if op.shifted == 0
            tile_cmul!(dst, o, spec, xr, w.w0, wr)
            continue
        end
        xh = specbase + (f.l0chan[op.shifted] - 1) * 2TILE
        wh = f.l0shift[op.shifted] * 2TILE
        if f.fractional
            a = w.anchor[base+i]
            phasor16!(w.p, T(real(a)), T(imag(a)), f.frtab, (base + i - 1) * 2TILE)
            tile_cmaddl1!(dst, o, spec, xr, w.w0, wr, spec, xh, w.w0, wh, w.p, 0)
        else
            tile_cmaddl1!(dst, o, spec, xr, w.w0, wr, spec, xh, w.w0, wh, w.q, Int(op.delay) * 2TILE)
        end
    end
end

# The level-l (l ≥ 2) merges `cols` of a tile, into `dst` (column c at row
# c - dbase) from `src` (column c at row c - sbase).
function tile_merges!(f::FDMTFFT{T}, w::TileWork{T}, l, cols, dst, dbase, src, sbase) where {T}
    ops = f.plan.ops[l+1]
    base = f.opbase[l+1]
    @inbounds for i in cols
        op = ops[i]
        o = (op.out - dbase) * 2TILE
        r = (op.ref - sbase) * 2TILE
        if op.shifted == 0
            copyto!(dst, o + 1, src, r + 1, 2TILE)
            continue
        end
        h = (op.shifted - sbase) * 2TILE
        if f.fractional
            a = w.anchor[base+i]
            tile_cmaddfrac!(dst, o, src, r, src, h, f.frtab, (base + i - 1) * 2TILE,
                            T(real(a)), T(imag(a)))
        else
            tile_cmadd!(dst, o, src, r, src, h, w.q, Int(op.delay) * 2TILE)
        end
    end
end

# p = a ⋅ W^(shift j), j < TILE (split layout), from a merge's table.
@inline function phasor16!(p, ar, ai, fr, fo)
    @inbounds @simd for j = 1:TILE
        wr, wi = fr[fo+j], fr[fo+TILE+j]
        p[j] = ar * wr - ai * wi
        p[TILE+j] = ar * wi + ai * wr
    end
end

# Output samples o0 + (1:cnt) of every trial, from transform sample skip + 1:
# the output spectra are transformed in place, BATCH trials at a time.
function fft_inverse!(out, f::FDMTFFT{T}, o0) where {T}
    nd = size(out, 2)
    cnt = min(f.hop, size(out, 1) - o0)
    nbatch = cld(nd, BATCH)
    tchunks(nbatch, nd * f.n) do range, task
        r = f.rscratch[task]
        for bt in range
            d₁ = (bt - 1) * BATCH + 1
            mul!(r, f.bwd, view(f.outspec, :, d₁:d₁+BATCH-1))   # overwrites its input
            for (b, d) in enumerate(d₁:min(d₁ + BATCH - 1, nd))
                if out isa Matrix{Float32} && T === Float32
                    streamcopy!(vec(out), (d - 1) * size(out, 1) + o0, vec(r), (b - 1) * f.n + f.skip, cnt)
                else
                    copyto!(view(out, :, d), o0 + 1, view(r, :, b), f.skip + 1, cnt)
                end
            end
            streamfence()
        end
    end
end

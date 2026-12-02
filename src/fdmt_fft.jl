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
=#

using FFTW: FFTW
using LinearAlgebra: mul!

const GUARD = 64

"""
    FDMTFFT(plan::FDMTPlan; box_smearing = true, fractional = true, T = Float32)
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
"""
struct FDMTFFT{T<:AbstractFloat,F,B}
    plan::FDMTPlan
    box::Bool
    fractional::Bool
    n::Int                            # FFT length (of a segment)
    nbins::Int
    overlap::Int                      # input history (valid mode)
    latency::Int
    nseg::Int                         # overlap-save segments per block
    hop::Int                          # output samples per segment
    skip::Int                         # transform sample of a segment's first output, minus 1
    zeros::Int                        # zeros before the history in the virtual input
    shifts::Vector{Vector{Float64}}   # merge shifts, per level and op
    twiddle::Vector{Complex{Float64}} # W^m = exp(-2πi m / N)
    bufs::NTuple{2,Matrix{Complex{T}}}
    hist::Matrix{T}                   # last `overlap` samples of each channel
    fwd::F
    bwd::B
    rscratch::Vector{Vector{T}}
    cscratch::Vector{Vector{Complex{T}}}
    wscratch::Vector{Vector{Complex{Float64}}}
end

function FDMTFFT(plan::FDMTPlan; box_smearing::Bool = true, fractional::Bool = true,
                 T::Type{<:AbstractFloat} = Float32, flags = FFTW.ESTIMATE)
    p = plan
    shifts, fsupport = mergeshifts(p, box_smearing, fractional)
    n, nseg, hop, skip, nzeros, overlap, latency = geometry(p, fractional, fsupport)
    nbins = n ÷ 2 + 1
    bufs = ntuple(b -> zeros(Complex{T}, nbins, maximum(p.ncols[b:2:end]; init = 0)), 2)
    twiddle = [cispi(-2m / n) for m = 0:n-1]
    nt = Threads.nthreads()
    rscratch = [zeros(T, n) for _ = 1:nt]
    cscratch = [zeros(Complex{T}, nbins) for _ = 1:nt]
    wscratch = [zeros(Complex{Float64}, nbins) for _ = 1:nt]
    fwd = FFTW.plan_rfft(rscratch[1]; flags, num_threads = 1)
    bwd = FFTW.plan_brfft(cscratch[1], n; flags, num_threads = 1)
    hist = zeros(T, overlap, p.nchans)
    return FDMTFFT(p, box_smearing, fractional, n, nbins, overlap, latency, nseg, hop, skip,
                   nzeros, shifts, twiddle, bufs, hist, fwd, bwd, rscratch, cscratch, wscratch)
end

function FDMTFFT(f_min, f_max, nchans::Integer, nsamps::Integer, tsamp, trials;
                 box_smearing::Bool = true, fractional::Bool = true,
                 T::Type{<:AbstractFloat} = Float32, flags = FFTW.ESTIMATE, kw...)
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
        fft_level0!(f.bufs[1], f, x, seg * f.hop)
        for l = 1:p.niters
            fft_merge_level!(f.bufs[l%2+1], f.bufs[(l-1)%2+1], p.ops[l+1], f.shifts[l+1], f)
        end
        fft_inverse!(out, f, f.bufs[p.niters%2+1], seg * f.hop)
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

# Level 0: each channel's segment of v = [zeros | history | block | zeros]
# (from sample p0 on) is transformed once, and each of its rows is the
# spectrum times its window.
function fft_level0!(buf::Matrix{Complex{T}}, f::FDMTFFT{T}, x, p0) where {T}
    p = f.plan
    n, nb, ov, ns, z₀ = f.n, f.nbins, f.overlap, p.nsamps, f.zeros
    norm = 1 / n
    tchunks(p.nchans, p.ncols[1] * nb) do range, ch
        r, z, w = f.rscratch[ch], f.cscratch[ch], f.wscratch[ch]
        for c in range
            fill!(r, zero(T))
            # v[i] (0-based): history at z₀ + (0:ov-1), block at z₀ + ov + (0:ns-1).
            @inbounds for i = max(z₀, p0):min(z₀ + ov, p0 + n)-1
                r[i-p0+1] = f.hist[i-z₀+1, c]
            end
            @inbounds for i = max(z₀ + ov, p0):min(z₀ + ov + ns, p0 + n)-1
                r[i-p0+1] = x[i-z₀-ov+1, c]
            end
            mul!(z, f.fwd, r)

            g = p.grids[1][c]
            o = p.offsets[1][c]
            if f.box
                # Box sums Σ_{u ≤ s} W^(u k), extended one width at a time.
                fill!(w, 0)
                for s = 0:maximum(abs, g)
                    addphasor!(w, f.twiddle, s)
                    scale = norm * boxweight(s + 1)
                    for r₁ in (rowof(g, s), s == 0 ? 0 : rowof(g, -s))
                        r₁ == 0 && continue
                        col = view(buf, :, o + r₁ - 1)
                        @inbounds for k = 1:nb
                            col[k] = Complex{T}(z[k] * w[k] * scale)
                        end
                    end
                end
            else
                for (r₁, dt) in enumerate(g)
                    col = view(buf, :, o + r₁ - 1)
                    m, step = 0, mod(abs(dt), n)
                    @inbounds for k = 1:nb
                        col[k] = Complex{T}(z[k] * f.twiddle[m+1] * norm)
                        m += step
                        m ≥ n && (m -= n)
                    end
                end
            end
        end
    end
end

# w[k] += W^(s k)
function addphasor!(w, twiddle, s)
    n = length(twiddle)
    m, step = 0, mod(s, n)
    @inbounds for k in eachindex(w)
        w[k] += twiddle[m+1]
        m += step
        m ≥ n && (m -= n)
    end
end

function fft_merge_level!(dst::Matrix{Complex{T}}, src, ops, shifts, f::FDMTFFT{T}) where {T}
    nb, n = f.nbins, f.n
    tforeach(length(ops), length(ops) * nb) do i
        op = @inbounds ops[i]
        o = view(dst, :, op.out)
        r = view(src, :, op.ref)
        if op.shifted == 0
            copyto!(o, r)
            return
        end
        h = view(src, :, op.shifted)
        s = @inbounds shifts[i]
        if !f.fractional || isinteger(s)
            # Whole samples: exact phasors from the table.
            m, step = 0, mod(Int(s), n)
            @inbounds for k = 1:nb
                o[k] = muladd(h[k], Complex{T}(f.twiddle[m+1]), r[k])
                m += step
                m ≥ n && (m -= n)
            end
        else
            # Fractional: a phasor recurrence, re-anchored every 64 bins.
            step = cispi(-2s / n)
            @inbounds for k₀ = 0:64:nb-1
                ph = cispi(-2 * rem(k₀ * s, n) / n)
                for k = k₀+1:min(k₀ + 64, nb)
                    o[k] = muladd(h[k], Complex{T}(ph), r[k])
                    ph *= step
                end
            end
        end
    end
end

# Output samples o0 + (1:cnt) of every trial, from transform sample skip + 1.
function fft_inverse!(out, f::FDMTFFT{T}, buf, o0) where {T}
    nd = size(out, 2)
    cnt = min(f.hop, size(out, 1) - o0)
    tchunks(nd, nd * f.n) do range, ch
        r, z = f.rscratch[ch], f.cscratch[ch]
        for d in range
            copyto!(z, view(buf, :, d))   # c2r overwrites its input
            mul!(r, f.bwd, z)
            copyto!(view(out, :, d), o0 + 1, r, f.skip + 1, cnt)
        end
    end
end

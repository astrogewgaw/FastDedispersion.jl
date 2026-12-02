#=
The FDMT plan: the sub-band tree, its delay grids, and the merge operations,
built exactly as dmt's FDMTPlan (lib/fdmt_plan_build.cpp), including its
single-precision arithmetic, so that both give the same trials and the same
output.

Conventions (dmt's):
- Channel `c` (1-based) spans `[f_min + (c - 1) df, f_min + c df)`, with
  `df = (f_max - f_min) / nchans`: channel 1 is the lowest.
- A delay trial `dt` is the dispersion delay across the whole band, in
  samples. Output sample `t` of a trial is referenced to the arrival time at
  `f_min`.
- The tree has `niters = ceil(log2(nchans))` merge levels. A node is split
  into a lower ("tail") child of `ceil(width / 2)` channels and an upper
  ("head") child; a single channel above level 0 is copied.
- A trial `dt` of a node is split as `dt_tail = round(dt * cff)` (the part of
  the delay across the lower child), `dt_head = dt - dt_tail`. For `dt ≥ 0`,
  `out[k] = tail[k] + head[k - dt_tail]`; for `dt < 0` the roles swap,
  `out[k] = head[k] + tail[k - |dt_head|]`.
- Only the trials the root needs are planned at each level (top-down
  pruning); at level 0 each channel gets the dense range between its smallest
  and largest delay.
=#

"""Dispersion constant in s MHz² cm³ / pc: `1 / 2.41e-4`, as dmt's `kDispConst`."""
const KDM = 1 / 2.41e-4

# `f⁻²` in single precision as dmt computes it: dmt is built with
# `-ffast-math`, under which GCC turns `std::pow(f, -2.0f)` into `1 / (f * f)`.
# The difference matters: `cff` subtracts nearly equal values, and a change of
# one ulp in `f⁻²` moves some delay splits across a rounding boundary.
@inline invsq(f::Float32) = 1.0f0 / (f * f)

"""
    cff(f_start, f_end, f_min, f_max)

The fraction of the dispersion delay across `[f_min, f_max]` that lies between
`f_start` and `f_end`, in single precision (as dmt's `utils::cff`).
"""
function cff(f_start::Float32, f_end::Float32, f_min::Float32, f_max::Float32)
    return (invsq(f_start) - invsq(f_end)) / (invsq(f_min) - invsq(f_max))
end

"""
    dmconv(f_min, f_max, tsamp)

The DM (in pc/cm³) per sample of delay across `[f_min, f_max]` (as dmt's
`utils::get_dmconv`).
"""
function dmconv(f_min::Float32, f_max::Float32, tsamp::Float32)
    return tsamp / Float32(KDM * Float64(invsq(f_min) - invsq(f_max)))
end

# Index of the element of the sorted `v` nearest to `x`, ties to the lower
# (dmt's `find_nearest_sorted_idx`).
function nearest(v::AbstractVector, x)
    i = searchsortedfirst(v, x)
    i > length(v) && return length(v)
    i > 1 && v[i-1] ≤ x ≤ v[i] && (x - v[i-1]) ≤ (v[i] - x) && return i - 1
    return i
end

# A node of the tree: channels `c₁:c₂` (1-based), and its children's indices
# in the level below (`head == 0` for a copy node).
struct TreeNode
    c₁::Int
    c₂::Int
    tail::Int
    head::Int
end

"""
    MergeOp

One row of a tree level: `out[k] = ref[k] + shifted[k - delay]`, with column
indices into the state of the op's level (`out`) and of the level below
(`ref`, `shifted`). `shifted == 0` marks a copy (`out = ref`). In `"valid"`
mode, samples before the block come from `hist[1:delay]`, a slice of the
engine's history at offset `hist`.
"""
struct MergeOp
    out::Int32
    ref::Int32
    shifted::Int32
    delay::Int32
    hist::Int32
end

"""
    FDMTPlan(fₕ, Δf, nf, δt, dms::AbstractVector; nt, mode = :valid)
    FDMTPlan(fₕ, Δf, nf, δt, dt_max::Integer; nt, dt_min = 0, dt_step = 1, mode = :valid)

The plan of an FDMT of `nf` channels, sampled every `δt` seconds, for blocks of
`nt` samples. Channel `c` (`1 ≤ c ≤ nf`, the rows of the data) is centred at
`fₕ - (c - 1) * Δf / nf` MHz, so `fₕ` is the centre of the highest channel and
`Δf` is the total bandwidth.

The trials are the DMs `dms` (pc cm⁻³), each converted to its nearest delay
trial (in samples across the band), or the delay trials
`dt_min:dt_step:dt_max`; a vector of integers is also taken as delay trials.
Negative trials are supported. The output's trials are [`dts`](@ref), or
[`dms`](@ref) in DM.

`mode` sets how the edges of a block are treated, as in dmt:
- `:valid`: `nt` outputs per block, with history carried between
  consecutive blocks, so that a stream processed block by block gives the
  same result as processed at once. The first outputs of a stream are partial
  sums over the zeros before it.
- `:full`: the transform of the block alone, zero outside it, with
  `nt + maximum(abs, dts)` outputs.
- `:roll`: the block taken as periodic, with `nt` outputs.

Internally the plan follows dmt: the band is held as its edges `f_min` and
`f_max`, with channel 1 the lowest, and all its arithmetic is in single
precision, so both give the same trials.
"""
struct FDMTPlan
    f_min::Float32
    f_max::Float32
    nchans::Int
    nsamps::Int
    tsamp::Float32
    mode::Symbol
    df::Float32
    niters::Int
    tree::Vector{Vector{TreeNode}}    # tree[l + 1]: nodes of level l
    grids::Vector{Vector{Vector{Int}}} # grids[l + 1][i]: delay trials of node i
    offsets::Vector{Vector{Int}}       # offsets[l + 1][i]: first column of node i
    edges::Vector{Vector{NTuple{2,Float32}}} # edges[l + 1][i]: (f_start, f_end) of node i
    ncols::Vector{Int}                 # columns (rows of trials) per level
    lengths::Vector{Int}               # samples per row, per level
    ops::Vector{Vector{MergeOp}}       # ops[l + 1], for l ≥ 1
    nhist::Int                         # tree history (valid mode), in samples
end

FDMTPlan(fₕ::Real, Δf::Real, nf::Integer, δt::Real, trials::Union{Integer,AbstractVector{<:Real}};
         nt::Integer, kw...) = fdmtplan(bandedges(fₕ, Δf, nf)..., nf, nt, δt, trials; kw...)

"""
    bandedges(fₕ, Δf, nf)

The edges `(f_min, f_max)` of the band of `nf` channels whose highest is
centred at `fₕ`, with total bandwidth `Δf`.
"""
function bandedges(fₕ, Δf, nf)
    Δf > 0 || throw(ArgumentError("Δf = $Δf must be positive."))
    f_max = Float64(fₕ) + Float64(Δf) / 2nf
    return f_max - Float64(Δf), f_max
end

"""
    fdmtplan(f_min, f_max, nchans, nsamps, tsamp, trials; kw...)

The plan in dmt's conventions: the band as its edges `[f_min, f_max]`, with
channel 1 the lowest. See [`FDMTPlan`](@ref).
"""
function fdmtplan(f_min, f_max, nchans::Integer, nsamps::Integer, tsamp, dt_max::Integer;
                  dt_min::Integer = 0, dt_step::Integer = 1, mode::Symbol = :valid)
    dt_min == 0 && dt_max == 0 && throw(ArgumentError("dt_max and dt_min cannot both be 0."))
    dt_min < dt_max || throw(ArgumentError("dt_min = $dt_min must be less than dt_max = $dt_max."))
    dt_step > 0 || throw(ArgumentError("dt_step = $dt_step must be positive."))
    dt_step ≤ dt_max - dt_min ||
        throw(ArgumentError("dt_step = $dt_step cannot exceed dt_max - dt_min = $(dt_max - dt_min)."))
    return fdmtplan(f_min, f_max, nchans, nsamps, tsamp, collect(Int, dt_min:dt_step:dt_max); mode)
end

function fdmtplan(f_min, f_max, nchans::Integer, nsamps::Integer, tsamp,
                  grid::AbstractVector{<:Real}; mode::Symbol = :valid)
    f_min, f_max, tsamp = Float32(f_min), Float32(f_max), Float32(tsamp)
    f_min > 0 || throw(ArgumentError("f_min = $f_min must be positive."))
    f_min < f_max || throw(ArgumentError("f_min = $f_min must be less than f_max = $f_max."))
    nchans ≥ 2 || throw(ArgumentError("nf = $nchans must be at least 2."))
    nsamps > 0 || throw(ArgumentError("nt = $nsamps must be positive."))
    tsamp > 0 || throw(ArgumentError("δt = $tsamp must be positive."))
    mode ∈ (:valid, :full, :roll) || throw(ArgumentError("mode must be :valid, :full or :roll."))
    isempty(grid) && throw(ArgumentError("The trial grid must not be empty."))

    root = if eltype(grid) <: Integer
        Int.(grid)
    else
        conv = Float64(dmconv(f_min, f_max, tsamp))
        [round(Int, Float64(Float32(dm)) / conv) for dm in grid]
    end
    root = unique!(sort!(root))
    all(iszero, root) && throw(ArgumentError("The grid needs at least one non-zero delay trial."))

    df = (f_max - f_min) / Float32(nchans)
    niters = ndigits(nchans - 1; base = 2)
    tree = buildtree(nchans, niters)
    active = activegrids(tree, root, f_min, df, niters)

    grids = Vector{Vector{Vector{Int}}}(undef, niters + 1)
    offsets = Vector{Vector{Int}}(undef, niters + 1)
    edges = Vector{Vector{NTuple{2,Float32}}}(undef, niters + 1)
    ncols = zeros(Int, niters + 1)
    lengths = zeros(Int, niters + 1)
    ops = [MergeOp[] for _ = 0:niters]

    # Level 0: each channel's dense range of delays.
    grids[1] = [isempty(a) ? [0] : collect(first(a):last(a)) for a in active[1]]
    offsets[1] = cumsum([0; length.(grids[1])[1:end-1]]) .+ 1
    ncols[1] = sum(length, grids[1])
    lengths[1] = nsamps
    edges[1] = [(f = chanfreq(f_min, df, c - 1); (f, f + df)) for c = 1:nchans]

    nhist = 0
    absmax = maximum(abs, root)
    for l = 1:niters
        nodes, prev = tree[l+1], tree[l]
        dtmax = maximum(g -> isempty(g) ? 0 : max(abs(first(g)), abs(last(g))), active[l+1])
        dtmax ≤ absmax || error("Level $l needs a delay of $dtmax > $absmax.")
        lengths[l+1] = nsamps + (mode === :full ? dtmax : 0)
        grids[l+1] = active[l+1]
        offsets[l+1] = Vector{Int}(undef, length(nodes))
        edges[l+1] = Vector{NTuple{2,Float32}}(undef, length(nodes))
        col = 1
        for (i, node) in enumerate(nodes)
            offsets[l+1][i] = col
            fs, fm, fe = nodefreqs(node, prev, f_min, df)
            edges[l+1][i] = (fs, fe)
            gt = grids[l][node.tail]
            ot = offsets[l][node.tail]
            if node.head == 0
                for dt in grids[l+1][i]
                    push!(ops[l+1], MergeOp(col, ot + nearest(gt, dt) - 1, 0, 0, 0))
                    col += 1
                end
                continue
            end
            gh = grids[l][node.head]
            oh = offsets[l][node.head]
            ϕ = cff(fs, fm, fs, fe)
            for dt in grids[l+1][i]
                dtt = round(Int, Float32(dt) * ϕ)
                dth = dt - dtt
                (dt ≥ 0 ? 0 ≤ dtt ≤ dt : dt ≤ dtt ≤ 0) || error("Invalid split of dt = $dt: $dtt.")
                ct = ot + nearest(gt, dtt) - 1
                ch = oh + nearest(gh, dth) - 1
                ref, shifted, delay = dt ≥ 0 ? (ct, ch, dtt) : (ch, ct, -dth)
                if mode !== :valid && delay ≥ lengths[l]
                    throw(ArgumentError("A delay of $delay samples does not fit in a block of " *
                                        "$(lengths[l]) samples in mode :$mode."))
                end
                hist = 0
                if mode === :valid && delay > 0
                    hist = nhist + 1
                    nhist += delay
                end
                push!(ops[l+1], MergeOp(col, ref, shifted, delay, hist))
                col += 1
            end
        end
        ncols[l+1] = col - 1
    end
    return FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, mode, df, niters, tree, grids,
                    offsets, edges, ncols, lengths, ops, nhist)
end

# `df * c + f`, fused into one rounding, as GCC contracts it in dmt's build
# (`-ffast-math` with an FMA-capable `-march`).
chanfreq(f_min::Float32, df::Float32, c::Integer) = fma(df, Float32(c), f_min)

# Lower edge, split and upper edge of a node (dmt's `node_freqs`), with the
# 0-based channel `c₁ - 1` of its lower edge.
function nodefreqs(node::TreeNode, prev, f_min, df)
    fs = chanfreq(f_min, df, node.c₁ - 1)
    t = prev[node.tail]
    fm = chanfreq(fs, df, t.c₂ - t.c₁ + 1)
    fe = chanfreq(fs, df, node.c₂ - node.c₁ + 1)
    return fs, fm, fe
end

# The tree, top-down (dmt's `build_tree`, without staggered sub-bands).
function buildtree(nchans, niters)
    tree = [TreeNode[] for _ = 0:niters]
    tree[niters+1] = [TreeNode(1, nchans, 0, 0)]
    for l = niters:-1:1
        cur, prev = tree[l+1], tree[l]
        for (i, n) in enumerate(cur)
            w = n.c₂ - n.c₁ + 1
            if w ≥ 2
                mid = n.c₁ + cld(w, 2)
                push!(prev, TreeNode(n.c₁, mid - 1, 0, 0), TreeNode(mid, n.c₂, 0, 0))
                cur[i] = TreeNode(n.c₁, n.c₂, length(prev) - 1, length(prev))
            else
                push!(prev, TreeNode(n.c₁, n.c₂, 0, 0))
                cur[i] = TreeNode(n.c₁, n.c₂, length(prev), 0)
            end
        end
    end
    return tree
end

# The trials each node needs, top-down (dmt's `determine_active_grids`).
function activegrids(tree, root, f_min, df, niters)
    active = [[Int[] for _ in tree[l+1]] for l = 0:niters]
    active[niters+1][1] = copy(root)
    for l = niters:-1:1
        prev = tree[l]
        for (i, node) in enumerate(tree[l+1])
            dts = active[l+1][i]
            isempty(dts) && continue
            if node.head == 0
                append!(active[l][node.tail], dts)
                continue
            end
            fs, fm, fe = nodefreqs(node, prev, f_min, df)
            ϕ = cff(fs, fm, fs, fe)
            for dt in dts
                dtt = round(Int, Float32(dt) * ϕ)
                push!(active[l][node.tail], dtt)
                push!(active[l][node.head], dt - dtt)
            end
        end
        foreach(v -> unique!(sort!(v)), active[l])
    end
    return active
end

"""The delay trials (in samples across the band) of the output's rows."""
dts(p::FDMTPlan) = p.grids[end][1]

"""The DMs (in pc/cm³) of the output's rows, as dmt's `dm_grid_final`."""
dms(p::FDMTPlan) = Float32.(dts(p)) .* dmconv(p.f_min, p.f_max, p.tsamp)

"""The number of trials of the output."""
ndms(p::FDMTPlan) = length(dts(p))

"""
    nsamples(plan, nt = plan.nt)

The number of output samples from a block of `nt` input samples, which must be
the plan's block length.
"""
function nsamples(p::FDMTPlan, nt::Integer = p.nsamps)
    nt == p.nsamps || throw(DimensionMismatch("The plan takes blocks of $(p.nsamps) samples, not $nt."))
    return p.lengths[end]
end

Base.show(io::IO, p::FDMTPlan) = print(
    io, "FDMTPlan($(p.nchans) channels × $(p.nsamps) samples → $(ndms(p)) trials, ",
    "$(p.niters) levels, mode = :$(p.mode))")

# Run `f(i)` for `i ∈ 1:n`, threaded if there is enough `work` to be worth it.
function tforeach(f, n::Integer, work::Integer)
    if Threads.nthreads() == 1 || work < 1 << 16 || n ≤ 1
        for i = 1:n
            f(i)
        end
    else
        Threads.@threads for i = 1:n
            f(i)
        end
    end
    return nothing
end

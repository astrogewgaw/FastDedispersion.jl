#=
The FDMT tree, built once and shared by both engines (time domain and Fourier).

The recursion of the original (pyfdmt-style) implementation is carried out here
on metadata only. Each node of the tree is a contiguous block of channels, with
a contiguous range of delays `y₀:yₙ` (in samples, across the node) that its
parent needs. The tree is then levelised top-down (root at the highest level,
children always one level below their parent) so that a level only ever reads
from the level directly beneath it, and the whole transform runs iteratively
with two ping-pong buffers. Leaves (single channels) may sit at any level; they
are initialised straight into that level's buffer, so no copy operations are
needed for unbalanced trees.

Buffers are time-major: every (node, delay) row is one contiguous column.
=#

mutable struct Node
    c₁::Int       # first channel (highest frequency) of this node
    c₂::Int       # last channel (lowest frequency) of this node
    fₕ::Float64
    fₗ::Float64
    y₀::Int       # delay range (in samples, across the node) needed by the parent
    yₙ::Int
    head::Int     # child node indices (0 for a leaf)
    tail::Int
    height::Int
    level::Int
    col::Int      # first column in its level's buffer
end

isleaf(n::Node) = n.head == 0
ncolumns(n::Node) = isleaf(n) ? 1 : n.yₙ - n.y₀ + 1

# A single channel has no internal delay, so all its rows are one column.
colof(n::Node, y) = isleaf(n) ? n.col : n.col + (y - n.y₀)

"""
    MergeOp

`out[t] = head[t] + tail[t + shift]`, with columns indexed into the buffer of
the op's level (`out`) and of the level beneath it (`head`, `tail`).
"""
struct MergeOp
    out::Int32
    head::Int32
    tail::Int32
    shift::Int32
end

"""
    InitOp

Copy input channel `chan` into column `out` of the op's level.
"""
struct InitOp
    out::Int32
    chan::Int32
end

struct FDMTTree
    nf::Int
    nt::Int
    fₕ::Float64
    fₗ::Float64
    δt::Float64
    y₀::Int
    yₙ::Int
    mode::Symbol
    split::Symbol
    nodes::Vector{Node}               # nodes[1] is the root
    inits::Vector{Vector{InitOp}}     # indexed by level + 1
    merges::Vector{Vector{MergeOp}}   # indexed by level + 1
    fshifts::Vector{Vector{Float64}}  # fractional shifts, parallel to `merges`
    ncols::Vector{Int}                # columns used at each level
end

nlevels(tr::FDMTTree) = length(tr.ncols)
ndms(tr::FDMTTree) = tr.yₙ - tr.y₀ + 1
δdm(tr::FDMTTree) = tr.δt / Δξperdm(tr.fₕ, tr.fₗ)
dms(tr::FDMTTree) = (tr.y₀:tr.yₙ) .* δdm(tr)

function FDMTTree(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ; mode::Symbol = :roll, split::Symbol = :pyfdmt)
    nf ≥ 1 || throw(ArgumentError("Need at least one channel."))
    nt ≥ 1 || throw(ArgumentError("Need at least one sample."))
    (nf == 1 ? fₕ ≥ fₗ : fₕ > fₗ) || throw(ArgumentError("fₕ ≯ fₗ."))
    dmₙ ≥ dm₀ || throw(ArgumentError("dmₙ < dm₀."))
    mode ∈ (:roll, :nowrap) || throw(ArgumentError("mode must be :roll or :nowrap."))
    split ∈ (:pyfdmt, :channel) || throw(ArgumentError("split must be :pyfdmt or :channel."))

    δ = δt / Δξperdm(fₕ, fₗ)
    y₀ = nf == 1 ? 0 : round(Int, dm₀ / δ)
    yₙ = nf == 1 ? 0 : round(Int, ceil(dmₙ / δ))

    nodes = Node[]
    build!(nodes, 1, nf, Float64(fₕ), Float64(fₗ), y₀, yₙ, split)

    # Levelise top-down.
    L = nodes[1].height
    nodes[1].level = L
    for n in nodes
        isleaf(n) && continue
        nodes[n.head].level = n.level - 1
        nodes[n.tail].level = n.level - 1
    end

    # Assign columns per level.
    ncols = zeros(Int, L + 1)
    for n in nodes
        n.col = ncols[n.level+1] + 1
        ncols[n.level+1] += ncolumns(n)
    end

    inits = [InitOp[] for _ = 0:L]
    merges = [MergeOp[] for _ = 0:L]
    fshifts = [Float64[] for _ = 0:L]

    # Mean timing error (in samples) of each node's rows, used for the
    # fractional shifts of the Fourier engine. Processed children-first.
    E = Vector{Vector{Float64}}(undef, length(nodes))
    Su = zeros(length(nodes))      # Σ f⁻² over the node's channels
    nc = zeros(Int, length(nodes)) # number of channels

    for k in reverse(eachindex(nodes))
        n = nodes[k]
        if isleaf(n)
            push!(inits[n.level+1], InitOp(n.col, n.c₁))
            E[k] = [0.0]
            Su[k] = n.fₕ^-2
            nc[k] = 1
            continue
        end
        h, t = nodes[n.head], nodes[n.tail]
        ξ, ξh, ξt = Δξperdm(n.fₕ, n.fₗ), Δξperdm(h.fₕ, h.fₗ), Δξperdm(t.fₕ, t.fₗ)
        Su[k] = Su[n.head] + Su[n.tail]
        nc[k] = nc[n.head] + nc[n.tail]

        utop = n.fₕ^-2
        Δu, Δuh, Δut = n.fₗ^-2 - utop, h.fₗ^-2 - h.fₕ^-2, t.fₗ^-2 - t.fₕ^-2
        Kh = Su[n.head] / nc[n.head] - utop         # mean (u_c - u_top) over head
        Kt = Su[n.tail] / nc[n.tail] - utop         # ... over tail, rel. node top
        Ktl = Su[n.tail] / nc[n.tail] - t.fₕ^-2     # ... over tail, rel. tail top
        Ek = Vector{Float64}(undef, ncolumns(n))

        for y = n.y₀:n.yₙ
            yₕ = childrow(y, ξh, ξ)
            yₜ = childrow(y, ξt, ξ)
            isleaf(h) || @assert h.y₀ ≤ yₕ ≤ h.yₙ
            isleaf(t) || @assert t.y₀ ≤ yₜ ≤ t.yₙ
            push!(merges[n.level+1], MergeOp(colof(n, y), colof(h, yₕ), colof(t, yₜ), y - yₜ))

            # Shift the tail so that the mean timing errors of head and tail
            # coincide; the node then inherits the head's mean error.
            D = y / Δu
            Dh = Δuh > 0 ? yₕ / Δuh : 0.0
            Dt = Δut > 0 ? yₜ / Δut : 0.0
            Eh = E[n.head][isleaf(h) ? 1 : yₕ-h.y₀+1]
            Et = E[n.tail][isleaf(t) ? 1 : yₜ-t.y₀+1]
            errh = Eh + (Dh - D) * Kh
            push!(fshifts[n.level+1], errh - Et - Dt * Ktl + D * Kt)
            Ek[y-n.y₀+1] = errh
        end
        E[k] = Ek
    end

    FDMTTree(nf, nt, fₕ, fₗ, δt, y₀, yₙ, mode, split, nodes, inits, merges, fshifts, ncols)
end

function build!(nodes, c₁, c₂, fₕ, fₗ, y₀, yₙ, split)
    push!(nodes, Node(c₁, c₂, fₕ, fₗ, y₀, yₙ, 0, 0, 0, 0, 0))
    k = length(nodes)
    nf = c₂ - c₁ + 1
    nf == 1 && return k

    # Same frequency bookkeeping as the original implementation.
    δf = (fₕ - fₗ) / nf
    i = if split === :pyfdmt
        fᵢ = (0.5 * (fₗ^-2 + fₕ^-2))^-0.5
        round(Int, (fₕ - fᵢ) / δf)
    else
        cld(nf, 2)
    end
    i = clamp(i, 1, nf - 1)
    hₕ, hₗ = fₕ, fₕ - (i - 1) * δf
    tₕ, tₗ = fₕ - i * δf, fₗ

    ξ, ξh, ξt = Δξperdm(fₕ, fₗ), Δξperdm(hₕ, hₗ), Δξperdm(tₕ, tₗ)
    h = build!(nodes, c₁, c₁ + i - 1, hₕ, hₗ, childrow(y₀, ξh, ξ), childrow(yₙ, ξh, ξ), split)
    t = build!(nodes, c₁ + i, c₂, tₕ, tₗ, childrow(y₀, ξt, ξ), childrow(yₙ, ξt, ξ), split)

    n = nodes[k]
    n.head, n.tail = h, t
    n.height = 1 + max(nodes[h].height, nodes[t].height)
    return k
end

# Run `f(i)` for `i ∈ 1:n`, threaded if there is enough `work` to be worth it.
function tforeach(f, n::Integer, work::Integer)
    if Threads.nthreads() == 1 || work < 1 << 16 || n == 1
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

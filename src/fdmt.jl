"""
    FDMTPlan(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ; T = Float32, mode = :roll, split = :pyfdmt)

Precompute everything needed to run the FDMT on blocks of `nf × nt` data with
frequencies from `fₕ` to `fₗ` (in MHz), a sampling time of `δt` (in seconds),
over DMs from `dm₀` to `dmₙ` (in pc cm⁻³). Run it with [`fdmt!`](@ref).

Keywords:
- `T`: the element type used for accumulation (`Float32` by default).
- `mode`: `:roll` wraps samples shifted out of the block around to its start
  (as `circshift` does); `:nowrap` drops them instead.
- `split`: `:pyfdmt` splits each sub-band where the mean of `f⁻²` lies, as the
  original implementation did; `:channel` splits it into two halves by channel
  count, which gives a balanced tree.

The plan owns its work buffers, so do not run it from two tasks at once.
"""
struct FDMTPlan{T<:AbstractFloat}
    tree::FDMTTree
    bufs::NTuple{2,Matrix{T}}
end

function FDMTPlan(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ; T::Type{<:AbstractFloat} = Float32, kw...)
    tree = FDMTTree(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ; kw...)
    bufs = ntuple(2) do b
        Matrix{T}(undef, nt, maximum(tree.ncols[b:2:end]; init = 0))
    end
    FDMTPlan{T}(tree, bufs)
end

ndms(p::FDMTPlan) = ndms(p.tree)

"""
    dms(plan)

The DM (in pc cm⁻³) of each row of the output of the plan.
"""
dms(p::FDMTPlan) = dms(p.tree)

Base.show(io::IO, p::FDMTPlan{T}) where {T} = print(
    io,
    "FDMTPlan{$T}($(p.tree.nf) channels × $(p.tree.nt) samples → $(ndms(p)) DMs, ",
    "$(nlevels(p.tree)) levels, mode = :$(p.tree.mode))",
)

"""
    fdmt!(out, plan, data; timemajor = false)

Run the FDMT `plan` on `data` (of size `nf × nt`, highest frequency first, of
any real element type) and write the result to `out`. `out` is `ndm × nt` by
default, or `nt × ndm` if `timemajor` is set (which avoids a transpose).
"""
function fdmt!(out::AbstractMatrix, p::FDMTPlan, data::AbstractMatrix; timemajor::Bool = false)
    tr = p.tree
    size(data) == (tr.nf, tr.nt) ||
        throw(DimensionMismatch("data is $(size(data)), plan expects $((tr.nf, tr.nt))."))
    expected = timemajor ? (tr.nt, ndms(tr)) : (ndms(tr), tr.nt)
    size(out) == expected ||
        throw(DimensionMismatch("out is $(size(out)), expected $expected."))

    for l = 0:nlevels(tr)-1
        dst = p.bufs[l%2+1]
        src = p.bufs[(l+1)%2+1]
        init_level!(dst, data, tr.inits[l+1])
        merge_level!(dst, src, tr.merges[l+1], Val(tr.mode))
    end

    root = tr.nodes[1]
    buf = p.bufs[root.level%2+1]
    timemajor ? writeout_timemajor!(out, buf, root) : writeout!(out, buf, root)
    return out
end

"""
    fastdd(I, fₕ, fₗ, δt, dm₀, dmₙ; kw...)

Compute the DM transform of the `nf × nt` dynamic spectrum `I`, with
frequencies from `fₕ` to `fₗ` (in MHz), a sampling time of `δt` (in seconds),
for DMs from `dm₀` to `dmₙ` (in pc cm⁻³). Returns an `ndm × nt` matrix. The
keywords are those of [`FDMTPlan`](@ref). To process many blocks of the same
shape, build an `FDMTPlan` once and call [`fdmt!`](@ref) instead.
"""
function fastdd(I::AbstractMatrix, fₕ, fₗ, δt, dm₀, dmₙ; T = Float32, kw...)
    p = FDMTPlan(size(I)..., fₕ, fₗ, δt, dm₀, dmₙ; T, kw...)
    fdmt!(Matrix{T}(undef, ndms(p), size(I, 2)), p, I)
end

function init_level!(dst::Matrix{T}, data, ops) where {T}
    nt = size(dst, 1)
    tforeach(length(ops), length(ops) * nt) do i
        op = @inbounds ops[i]
        col = view(dst, :, op.out)
        @inbounds for t = 1:nt
            col[t] = T(data[op.chan, t])
        end
    end
end

function merge_level!(dst, src, ops, mode)
    nt = size(dst, 1)
    tforeach(length(ops), length(ops) * nt) do i
        op = @inbounds ops[i]
        merge!(view(dst, :, op.out), view(src, :, op.head), view(src, :, op.tail), op.shift, nt, mode)
    end
end

# out[t] = head[t] + tail[mod1(t + s, nt)]
@inline function merge!(o, h, tl, s, nt, ::Val{:roll})
    s = mod(s, nt)
    m = nt - s
    @inbounds @simd for t = 1:m
        o[t] = h[t] + tl[t+s]
    end
    @inbounds @simd for t = m+1:nt
        o[t] = h[t] + tl[t+s-nt]
    end
end

# out[t] = head[t] + (1 ≤ t + s ≤ nt ? tail[t + s] : 0)
@inline function merge!(o, h, tl, s, nt, ::Val{:nowrap})
    if s ≥ 0
        m = max(nt - s, 0)
        @inbounds @simd for t = 1:m
            o[t] = h[t] + tl[t+s]
        end
        @inbounds @simd for t = m+1:nt
            o[t] = h[t]
        end
    else
        a = min(-s, nt)
        @inbounds @simd for t = 1:a
            o[t] = h[t]
        end
        @inbounds @simd for t = a+1:nt
            o[t] = h[t] + tl[t+s]
        end
    end
end

# out[r, t] = buf[t, root column of row r], as a blocked transpose.
function writeout!(out, buf, root::Node; B = 64)
    nd, nt = size(out)
    leaf = isleaf(root)
    tforeach(cld(nd, B), nd * nt) do bi
        r₁, r₂ = (bi - 1) * B + 1, min(bi * B, nd)
        for t₀ = 1:B:nt
            t₂ = min(t₀ + B - 1, nt)
            @inbounds for r = r₁:r₂
                c = leaf ? root.col : root.col + r - 1
                for t = t₀:t₂
                    out[r, t] = buf[t, c]
                end
            end
        end
    end
end

function writeout_timemajor!(out, buf, root::Node)
    nt, nd = size(out)
    tforeach(nd, nd * nt) do r
        c = isleaf(root) ? root.col : root.col + r - 1
        copyto!(view(out, :, r), view(buf, :, c))
    end
end

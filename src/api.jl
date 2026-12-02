# The public entry points, shared by both engines.

"""
    fastdd!(out, I, engine) -> out

Run the FDMT on the block `I`, an `nf × nt` dynamic spectrum with the highest
channel first, and write the result to `out`, an `nsamples(engine) ×
ndms(engine)` matrix with each column the time series at one DM. Output sample
`t` of trial `d` is referenced to the arrival time at the bottom of the band.
In `:valid` mode, consecutive calls process consecutive blocks of one stream.

Each channel is read as a contiguous series, so `I` is used as is when it is a
lazy transpose of time-first `nt × nf` data (`transpose(It)`, `It'` or a
`PermutedDimsArray`), and copied to that layout otherwise.
"""
fastdd!(out::DenseMatrix, I::AbstractMatrix{<:Real}, f::Union{FDMT,FDMTFFT}) =
    _fastdd!(out, f, lowfirst(I, f.plan))

# The time-first `nt × nf` view of `I` with channel 1 the lowest, as the
# engines index it.
function lowfirst(I::AbstractMatrix, p::FDMTPlan)
    size(I) == (p.nchans, p.nsamps) ||
        throw(DimensionMismatch("I is $(size(I)), the plan expects $((p.nchans, p.nsamps))."))
    return view(timefirst(I), :, p.nchans:-1:1)
end

"""
    fastdd(I, engine) -> Matrix
    fastdd(I, plan::FDMTPlan; kw...) -> Matrix
    fastdd(I, fₕ, Δf, δt, dms_or_dt_max; kw...) -> Matrix

The allocating forms of [`fastdd!`](@ref). The second builds an [`FDMT`](@ref)
engine from `plan` (keywords as for `FDMT`), and the third also the plan, with
`nf, nt = size(I)` (keywords as for [`FDMTPlan`](@ref) and `FDMT`).
"""
fastdd(I::AbstractMatrix{<:Real}, f::Union{FDMT{T},FDMTFFT{T}}) where {T} =
    fastdd!(Matrix{T}(undef, nsamples(f), ndms(f)), I, f)

fastdd(I::AbstractMatrix{<:Real}, p::FDMTPlan; kw...) = fastdd(I, FDMT(p; kw...))

fastdd(I::AbstractMatrix{<:Real}, fₕ::Real, Δf::Real, δt::Real, trials; kw...) =
    fastdd(I, FDMT(fₕ, Δf, size(I, 1), δt, trials; nt = size(I, 2), kw...))

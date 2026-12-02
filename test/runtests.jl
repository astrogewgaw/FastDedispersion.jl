using Test
using Random
using FastDedispersion
const FD = FastDedispersion

include("reference.jl")
using .Reference: fastdd_reference

function readfil()
    open(joinpath(@__DIR__, "data", "frb.fil")) do s
        seek(s, 360)
        reshape(read(s), 128, :)
    end
end

const f₀ = 499.21875
const Δf = 200.0
const FRBARGS = (f₀, f₀ - Δf + 0.5 * (Δf / 128), 1.31072e-3, 900.0, 1100.0)

# Per-channel delays (in samples) that the tree applies for root row `y`,
# found by walking the merge ops. Row `y` of the output must then equal
# Σ_c data[c, t + offset_c] exactly.
function offsets(tr, y)
    ops = Dict{Tuple{Int,Int},FD.MergeOp}()
    for l in eachindex(tr.merges), op in tr.merges[l]
        ops[(l - 1, Int(op.out))] = op
    end
    o = zeros(Int, tr.nf)
    walk!(o, tr, ops, 1, y)
    return o
end

function walk!(o, tr, ops, k, y)
    n = tr.nodes[k]
    FD.isleaf(n) && return
    h, t = tr.nodes[n.head], tr.nodes[n.tail]
    ξ, ξh, ξt = FD.Δξperdm(n.fₕ, n.fₗ), FD.Δξperdm(h.fₕ, h.fₗ), FD.Δξperdm(t.fₕ, t.fₗ)
    walk!(o, tr, ops, n.head, FD.childrow(y, ξh, ξ))
    walk!(o, tr, ops, n.tail, FD.childrow(y, ξt, ξ))
    o[t.c₁:t.c₂] .+= ops[(n.level, FD.colof(n, y))].shift
end

function shiftsum(x, o, mode)
    nf, nt = size(x)
    out = zeros(Float64, nt)
    for c = 1:nf, t = 1:nt
        τ = t + o[c]
        if mode === :roll
            out[t] += x[c, mod1(τ, nt)]
        elseif 1 ≤ τ ≤ nt
            out[t] += x[c, τ]
        end
    end
    return out
end

@testset "FastDedispersion.jl" begin
    @testset "FRB in frb.fil" begin
        data = readfil()
        dmt = fastdd(data, FRBARGS...)
        @test dmt == fastdd_reference(data, FRBARGS...)

        δt = FRBARGS[3]
        nt = size(dmt, 2)
        t = range(0.0, nt * δt, nt)
        dmgrid = dms(FDMTPlan(size(data)..., FRBARGS...))
        @test length(dmgrid) == size(dmt, 1)
        dmmax, tmax = Tuple(argmax(dmt[1000:end, 2000:6000]))
        @test maximum(dmt) ≈ 7218.0
        @test t[2000+tmax] ≈ 5.0 atol = 0.5
        @test dmgrid[1000+dmmax] ≈ 1000.0 atol = 50.0
    end

    @testset "Matches the recursive reference" begin
        rng = Xoshiro(42)
        for (nf, nt, fₕ, fₗ, dm₀, dmₙ) in [
            (64, 1000, 1500.0, 1200.0, 0.0, 500.0),
            (37, 777, 400.0, 300.0, 10.0, 50.0),
            (5, 100, 1500.0, 1000.0, -20.0, 30.0),
            (2, 50, 800.0, 700.0, 0.0, 100.0),
            (128, 512, 500.0, 300.0, 0.0, 30.0),
        ]
            x = rand(rng, Float32, nf, nt)
            @test fastdd(x, fₕ, fₗ, 1e-3, dm₀, dmₙ) ≈ fastdd_reference(x, fₕ, fₗ, 1e-3, dm₀, dmₙ)
        end
    end

    @testset "Rows are exact shift-and-sums ($split, $mode)" for split in (:pyfdmt, :channel),
        mode in (:roll, :nowrap)

        rng = Xoshiro(7)
        nf, nt, fₕ, fₗ, δt = 48, 300, 1500.0, 1200.0, 1e-4
        x = rand(rng, -3:3, nf, nt)
        p = FDMTPlan(nf, nt, fₕ, fₗ, δt, -50.0, 200.0; T = Float64, split, mode)
        out = fdmt!(Matrix{Float64}(undef, FD.ndms(p), nt), p, x)
        for r in (1, 2, FD.ndms(p) ÷ 3, FD.ndms(p))
            y = p.tree.y₀ + r - 1
            @test out[r, :] == shiftsum(x, offsets(p.tree, y), mode)
        end
    end

    @testset "Plans, layouts and errors" begin
        data = readfil()
        p = FDMTPlan(size(data)..., FRBARGS...)
        out = Matrix{Float32}(undef, FD.ndms(p), size(data, 2))
        outT = Matrix{Float32}(undef, size(data, 2), FD.ndms(p))
        fdmt!(out, p, data)
        fdmt!(outT, p, data; timemajor = true)
        @test outT == permutedims(out)
        # Re-running a plan gives the same answer, and allocates only O(1).
        @test fdmt!(similar(out), p, data) == out
        @test @allocated(fdmt!(out, p, data)) < 100_000
        @test_throws DimensionMismatch fdmt!(outT, p, data)
        @test_throws DimensionMismatch fdmt!(out, p, data[1:64, :])
        @test_throws ArgumentError FDMTPlan(16, 100, 1200.0, 1500.0, 1e-3, 0.0, 10.0)
        @test_throws ArgumentError FDMTPlan(16, 100, 1500.0, 1200.0, 1e-3, 0.0, 10.0; mode = :foo)
    end

    @testset "FDMT-FFT ($mode)" for mode in (:roll, :nowrap)
        data = readfil()
        dmt = fastdd(data, FRBARGS...; mode)
        fft = fastdd_fft(data, FRBARGS...; mode)
        @test size(fft) == size(dmt)
        @test maximum(abs, fft .- dmt) < 1e-6 * maximum(abs, dmt) * size(data, 1)
        p = FDMTFFTPlan(size(data)..., FRBARGS...; mode, flags = FD.FFTW.ESTIMATE)
        outT = fdmt!(Matrix{Float32}(undef, size(data, 2), FD.ndms(p)), p, data; timemajor = true)
        @test outT ≈ permutedims(fft)

        # Fractional shifts: the FRB is still found where it should be.
        frac = fastdd_fft(data, FRBARGS...; mode, fractional = true)
        dmgrid = dms(p)
        dmmax, tmax = Tuple(argmax(frac[1000:end, 2000:6000]))
        @test dmgrid[1000+dmmax] ≈ 1000.0 atol = 50.0
        @test (2000 + tmax) * FRBARGS[3] ≈ 5.0 atol = 0.5
        @test maximum(frac) ≈ maximum(dmt) rtol = 0.05
    end
end

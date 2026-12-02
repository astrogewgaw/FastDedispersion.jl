using Test
using Random
using FastDedispersion
const FD = FastDedispersion
const EST = FD.FFTW.ESTIMATE   # quick FFT plans for the many test engines

# The SIGPROC file stores channels from the highest frequency down: reverse
# them, and put time first (nsamps × nchans).
function readfil()
    raw = open(joinpath(@__DIR__, "data", "frb.fil")) do s
        seek(s, 360)
        reshape(read(s), 128, :)
    end
    return Float32.(reverse(permutedims(raw), dims = 2))
end

# Per-channel delays (samples) and level-0 widths of trial `d`, traced through
# the plan's merge ops (as dmt's `trace_dm`).
function trace(p::FDMTPlan, d)
    ops = [Dict(Int(op.out) => op for op in p.ops[l+1]) for l = 0:p.niters]
    shifts = zeros(Int, p.nchans)
    widths = zeros(Int, p.nchans)
    walk!(shifts, widths, p, ops, p.niters, d, 0)
    return shifts, widths
end

function walk!(shifts, widths, p, ops, l, col, target)
    if l == 0
        c = findlast(≤(col), p.offsets[1])
        shifts[c] = target
        widths[c] = abs(p.grids[1][c][col-p.offsets[1][c]+1])
        return
    end
    op = ops[l+1][col]
    walk!(shifts, widths, p, ops, l - 1, op.ref, target)
    op.shifted == 0 || walk!(shifts, widths, p, ops, l - 1, op.shifted, target + op.delay)
end

# Row `d` of the transform of `x` (zero outside it), summed directly over
# `nout` samples: channel c contributes the mean of x[k - shift - s] for
# s = 0:width.
function direct(p::FDMTPlan, x, d; box = true, nout = size(x, 1))
    shifts, widths = trace(p, d)
    n = size(x, 1)
    at(j, c) = 1 ≤ j ≤ n ? Float64(x[j, c]) : 0.0
    y = zeros(Float64, nout)
    for c = 1:p.nchans, k = 1:nout
        if box
            w = FD.boxweight(widths[c] + 1)
            y[k] += w * sum(j -> at(j, c), k-shifts[c]-widths[c]:k-shifts[c])
        else
            y[k] += at(k - shifts[c] - widths[c], c)
        end
    end
    return y
end

@testset "FastDedispersion.jl" begin
    @testset "Plan" begin
        p = FDMTPlan(1200, 1600, 64, 1000, 1e-3, 200)
        @test dts(p) == 0:200
        @test ndms(p) == 201 && output_nsamps(p) == 1000
        @test dms(p) ≈ (0:200) .* FD.dmconv(1200.0f0, 1600.0f0, 1.0f-3)
        @test p.niters == 6
        @test dts(FDMTPlan(1200, 1600, 64, 1000, 1e-3, 200; dt_min = -50, dt_step = 5)) == -50:5:200
        @test output_nsamps(FDMTPlan(1200, 1600, 64, 1000, 1e-3, 200; mode = :full)) == 1200

        # A DM grid maps to its nearest delay trials, without duplicates.
        q = FDMTPlan(1200, 1600, 64, 1000, 1e-3, [10.0, 10.01, 3.0, 50.0])
        @test dts(q) == sort(unique(round.(Int, [3.0, 10.0, 50.0] ./ FD.dmconv(1200.0f0, 1600.0f0, 1.0f-3))))

        # Non-power-of-2 channel counts: every channel is a leaf of the tree.
        r = FDMTPlan(1200, 1600, 37, 500, 1e-3, 100)
        @test length(r.grids[1]) == 37 && r.niters == 6

        @test_throws ArgumentError FDMTPlan(1600, 1200, 64, 1000, 1e-3, 200)
        @test_throws ArgumentError FDMTPlan(1200, 1600, 1, 1000, 1e-3, 200)
        @test_throws ArgumentError FDMTPlan(1200, 1600, 64, 1000, 1e-3, 0)
        @test_throws ArgumentError FDMTPlan(1200, 1600, 64, 1000, 1e-3, 200; mode = :foo)
        @test_throws ArgumentError FDMTPlan(1200, 1600, 64, 1000, 1e-3, 200; dt_step = 0)
        # A delay longer than a block only works in :valid mode.
        @test_throws ArgumentError FDMTPlan(1200, 1600, 64, 100, 1e-3, 300; mode = :roll)
        @test FDMTPlan(1200, 1600, 64, 100, 1e-3, 300; mode = :valid) isa FDMTPlan
    end

    @testset "Box weights" begin
        for L = 1:2000
            w = FD.boxweight(L)
            @test abs(w * L - 1) ≤ 1 / 8
            @test w == Float32(round(2.0^(ceil(log2(L)) + 2) / L) / 2.0^(ceil(log2(L)) + 2))
        end
    end

    @testset "Rows are shift-and-sums (box = $box, $nchans chans)" for box in (true, false),
        nchans in (48, 64)

        x = randn(Xoshiro(nchans), Float32, 400, nchans)
        p = FDMTPlan(1200, 1600, nchans, 400, 1e-3, 120; dt_min = -40)
        y = dedisperse(FDMT(p; box_smearing = box), x)
        for d in (1, 41, 42, 100, ndms(p))
            @test y[:, d] ≈ direct(p, x, d; box) rtol = 1e-5
        end
    end

    @testset "Modes" begin
        x = randn(Xoshiro(3), Float32, 600, 32)
        args = (1200, 1600, 32, 600, 1e-3, 150)
        v = dedisperse(FDMT(FDMTPlan(args...; mode = :valid)), x)
        f = dedisperse(FDMT(FDMTPlan(args...; mode = :full)), x)
        r = dedisperse(FDMT(FDMTPlan(args...; mode = :roll)), x)
        @test size(f) == (750, 151)
        # A cold :valid block is the start of the :full transform.
        @test v == f[1:600, :]
        # :roll treats the block as periodic: rolling the input rolls the output.
        r2 = dedisperse(FDMT(FDMTPlan(args...; mode = :roll)), circshift(x, (100, 0)))
        @test r2 ≈ circshift(r, (100, 0)) rtol = 1e-5
    end

    @testset "Streaming in :valid mode (box = $box)" for box in (true, false)
        nb, n = 5, 300
        x = randn(Xoshiro(5), Float32, nb * n, 64)
        long = dedisperse(FDMT(FDMTPlan(1200, 1600, 64, nb * n, 1e-3, 700); box_smearing = box), x)
        f = FDMT(FDMTPlan(1200, 1600, 64, n, 1e-3, 700); box_smearing = box)
        blocks = reduce(vcat, [dedisperse(f, x[(b-1)*n+1:b*n, :]) for b = 1:nb])
        @test blocks == long
        # reset! starts a new stream.
        reset!(f)
        @test dedisperse(f, x[1:n, :]) == long[1:n, :]
    end

    @testset "Level fusion ($mode)" for mode in (:valid, :full, :roll)
        # Every fusion depth gives the same output, bit for bit: in :valid
        # mode over several blocks, with partial tiles and delays longer
        # than a tile and than a block.
        for (nchans, n, dt_max, kw) in [(64, 1300, 300, (;)), (37, 700, 250, (dt_min = -60,)),
                                        (128, 256, 900, (;))]
            mode !== :valid && dt_max ≥ n && continue
            p = FDMTPlan(1200, 1600, nchans, n, 1e-3, dt_max; mode, kw...)
            xs = [randn(Xoshiro(b), Float32, n, nchans) for b = 1:(mode === :valid ? 3 : 1)]
            for box in (true, false)
                f₀ = FDMT(p; box_smearing = box, fuse = 0)
                ref = [dedisperse(f₀, x) for x in xs]
                for F = 1:p.niters
                    f = FDMT(p; box_smearing = box, fuse = F)
                    @test [dedisperse(f, x) for x in xs] == ref
                end
            end
        end
        @test 0 ≤ FDMT(FDMTPlan(1200, 1600, 1024, 4096, 1e-4, 800; mode)).fuse ≤ 10
        @test_throws ArgumentError FDMT(FDMTPlan(1200, 1600, 64, 1000, 1e-3, 200; mode); fuse = :foo)
    end

    @testset "FRB in frb.fil" begin
        x = readfil()
        p = FDMTPlan(300.0, 500.0, 128, size(x, 1), 1.31072e-3, collect(950.0:0.5:1050.0))
        f = FDMT(p)
        # The sweep (29.5 s) is longer than the file: flush it with zeros.
        y = vcat(dedisperse(f, x), dedisperse(f, zero(x)))
        t, d = Tuple(argmax(y))
        @test dms(p)[d] ≈ 1000 atol = 5
        # Arrival at 500 MHz is 5 s; output times refer to f_min = 300 MHz.
        delay = FD.KDM * 1000 * (300.0^-2 - 500.0^-2)
        @test (t - 1) * 1.31072e-3 ≈ 5 + delay atol = 0.1
    end

    @testset "FDMT-FFT, integer delays ($mode)" for mode in (:valid, :full, :roll)
        x = randn(Xoshiro(4), Float32, 1500, 64)
        p = FDMTPlan(1200, 1600, 64, 1500, 1e-3, 300; dt_min = -30, mode)
        for box in (true, false)
            y = dedisperse(FDMTFFT(p; box_smearing = box, fractional = false, flags = EST), x)
            t = dedisperse(FDMT(p; box_smearing = box), x)
            # The time-domain FDMT's :full extension past the block is partial;
            # the Fourier one is the whole linear transform.
            @test y[1:1500, :] ≈ t[1:1500, :] rtol = 1e-5
            if mode === :full
                for d in (1, 31, 200, ndms(p))
                    @test y[:, d] ≈ direct(p, x, d; box, nout = output_nsamps(p)) rtol = 1e-5
                end
            end
        end
    end

    @testset "FDMT-FFT, streaming" begin
        nb, n = 4, 2000
        x = randn(Xoshiro(6), Float32, nb * n, 64)
        long = dedisperse(FDMTFFT(FDMTPlan(1200, 1600, 64, nb * n, 1e-3, 500); fractional = false, flags = EST), x)
        f = FDMTFFT(FDMTPlan(1200, 1600, 64, n, 1e-3, 500); fractional = false, flags = EST)
        blocks = reduce(vcat, [dedisperse(f, x[(b-1)*n+1:b*n, :]) for b = 1:nb])
        @test blocks ≈ long rtol = 1e-5
        @test dedisperse(reset!(f), x[1:n, :]) ≈ long[1:n, :] rtol = 1e-5
        # Long blocks are transformed in overlap-save segments.
        g = FDMTFFT(FDMTPlan(1200, 1600, 64, 65536, 1e-3, 500); fractional = false, flags = EST)
        @test g.nseg > 1
        y = dedisperse(g, randn(Xoshiro(7), Float32, 65536, 64))
        @test size(y) == (65536, 501)
    end

    @testset "FDMT-FFT, fractional delays" begin
        nchans, n = 64, 4096
        p = FDMTPlan(1200, 1600, nchans, n, 1e-3, 400)
        f = FDMTFFT(p; flags = EST)
        @test output_latency(f) == 64 && output_latency(FDMT(p)) == 0
        @test output_latency(FDMTFFT(FDMTPlan(1200, 1600, nchans, n, 1e-3, 400; mode = :full); flags = EST)) == 0
        # A pulse along the dispersion track of a trial: the fractional tree
        # finds it at that trial, 64 samples later (the latency).
        d, t₀ = 257, 1000
        shifts, widths = trace(p, d)
        x = zeros(Float32, n, nchans)
        for c = 1:nchans
            x[t₀-shifts[c]-widths[c]:t₀-shifts[c], c] .= 1
        end
        y = dedisperse(f, x)
        t, d′ = Tuple(argmax(y))
        @test abs(d′ - d) ≤ 2
        @test abs(t - (t₀ + output_latency(f))) ≤ 2
        @test maximum(y) ≈ maximum(dedisperse(FDMT(p), x)) rtol = 0.05
    end

    @testset "Engine" begin
        x = randn(Xoshiro(9), Float32, 2048, 128)
        f = FDMT(FDMTPlan(1200, 1600, 128, 2048, 1e-3, 500))
        out = dedisperse(f, x)
        @test dedisperse!(similar(out), f, x) isa Matrix{Float32}
        @test @allocated(dedisperse!(out, f, x)) < 100_000
        @test_throws DimensionMismatch dedisperse!(out, f, x[:, 1:64])
        @test_throws DimensionMismatch dedisperse!(out[1:100, :], f, x)
        # Integer input is converted exactly.
        xi = rand(Xoshiro(1), UInt8, 2048, 128)
        @test dedisperse(reset!(f), xi) == dedisperse(reset!(f), Float32.(xi))
    end
end

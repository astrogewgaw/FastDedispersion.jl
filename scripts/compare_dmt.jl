# Cross-check against dmt's FDMT and FDMTFFT (https://github.com/pravirkr/dmt).
#
# Not part of the test suite. scripts/CondaPkg.toml has CondaPkg.jl build
# dmtlib from source; the first run takes a few minutes.
#
#   julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
#   julia --project=scripts scripts/compare_dmt.jl
#
# Both sides plan the same trials (in single precision) and sum in the same
# order, so trial grids and outputs should agree exactly. That assumes dmtlib
# is built as in its releases: -ffast-math on a CPU target with FMA (any
# x86-64-v3 or newer, or ARM64), which FastDedispersion's plan reproduces. "valid"-mode cases
# stream several consecutive blocks through both. The script exits with
# status 1 if any case disagrees. FDMT-FFT goes through FFTs (FFTW on both
# sides, but not the same plans or summation order), so it is compared by the
# relative error max |Δ| / max |dmt|.
#
# The plans are built with the internal `fdmtplan`, which takes the band as
# dmt does, as its edges (exactly, in single precision), and the data is
# passed to `fastdd` as the nf × nt view, highest channel first, of the same
# memory.
using FastDedispersion: FDMT, FDMTFFT, dms, dts, fastdd, fdmtplan, ndms, output_latency
using PythonCall: pyconvert, pyimport
using Random: Xoshiro

const TSAMP = 1.0f-3

# Each case: name, band edges, nchans, nsamps, trials (dt_max, or a grid),
# keywords of the plan (`mode`, `dt_min`, `dt_step`), box smearing, blocks.
const L_BAND = (1200.0f0, 1600.0f0)
const ODD_BAND = (1210.37f0, 1519.71f0)   # channel frequencies are not exact
const P_BAND = (300.0f0, 500.0f0)

function cases()
    return [
        ("valid, box", L_BAND, 64, 2048, 300, (mode = :valid,), true, 3),
        ("valid, no box", L_BAND, 64, 2048, 300, (mode = :valid,), false, 3),
        ("full, box", L_BAND, 64, 2048, 300, (mode = :full,), true, 1),
        ("full, no box", L_BAND, 64, 2048, 300, (mode = :full,), false, 1),
        ("roll, box", L_BAND, 64, 2048, 300, (mode = :roll,), true, 1),
        ("roll, no box", L_BAND, 64, 2048, 300, (mode = :roll,), false, 1),
        ("100 chans, valid", L_BAND, 100, 1500, 400, (mode = :valid,), true, 3),
        ("37 chans, full", L_BAND, 37, 1000, 250, (mode = :full,), true, 1),
        ("negative dts, valid", L_BAND, 64, 2048, 150, (mode = :valid, dt_min = -150), true, 2),
        ("negative dts, full", L_BAND, 64, 2048, 150, (mode = :full, dt_min = -150), false, 1),
        ("dt_step 3, valid", L_BAND, 128, 4096, 900, (mode = :valid, dt_step = 3), true, 2),
        ("DM grid, valid", L_BAND, 64, 2048, Float32.(0:0.75:120), (mode = :valid,), true, 2),
        ("delay > block, valid", L_BAND, 64, 256, 600, (mode = :valid,), true, 4),
        ("1024 chans", L_BAND, 1024, 8192, 1500, (mode = :valid,), true, 1),
        ("odd band, 336 chans", ODD_BAND, 336, 4096, 700, (mode = :valid,), true, 2),
        ("odd band, 4096 chans", ODD_BAND, 4096, 2048, 1200, (mode = :full,), false, 1),
        ("odd band, DM grid", ODD_BAND, 200, 2048, Float32.(3.3:0.41:150), (mode = :roll,), true, 1),
        ("300-500 MHz, 128 chans", P_BAND, 128, 8192, 3000, (mode = :valid,), true, 2),
    ]
end

# FDMT-FFT cases: as above, plus fractional delays, and the tolerance on the
# relative error.
function fft_cases()
    return [
        ("FFT valid, int", L_BAND, 64, 2048, 300, (mode = :valid,), true, false, 3, 1e-5),
        ("FFT full, int", L_BAND, 64, 2048, 300, (mode = :full,), true, false, 1, 1e-5),
        ("FFT roll, int", L_BAND, 64, 2048, 300, (mode = :roll,), false, false, 1, 1e-5),
        ("FFT valid, frac", L_BAND, 64, 2048, 300, (mode = :valid,), true, true, 3, 1e-5),
        ("FFT valid, frac, no box", L_BAND, 64, 2048, 300, (mode = :valid,), false, true, 3, 1e-5),
        ("FFT full, frac", L_BAND, 64, 2048, 300, (mode = :full,), true, true, 1, 1e-5),
        ("FFT roll, frac", L_BAND, 64, 2048, 300, (mode = :roll,), true, true, 1, 1e-5),
        ("FFT 100 chans, frac", ODD_BAND, 100, 1500, 400, (mode = :valid,), true, true, 3, 1e-5),
        ("FFT negative dts, frac", L_BAND, 64, 2048, 150, (mode = :valid, dt_min = -150), true, true, 2, 1e-5),
        ("FFT DM grid, frac", P_BAND, 128, 4096, Float32.(10:0.5:60), (mode = :valid,), true, true, 2, 1e-5),
        # Long blocks go through overlap-save segments, chosen by the same
        # cost model on both sides (with fractional delays, the segments
        # change the output by the interpolation kernel's tail past the guard).
        ("FFT long block, int", L_BAND, 256, 65536, 500, (mode = :valid,), true, false, 2, 1e-5),
        ("FFT long block, frac", L_BAND, 256, 65536, 500, (mode = :valid,), true, true, 2, 1e-5),
        ("FFT long full, frac", L_BAND, 256, 65536, 500, (mode = :full,), true, true, 1, 1e-5),
    ]
end

function dmt_engine(dmtlib, np, (F_MIN, F_MAX), nchans, nsamps, trials, kw, box; fft = nothing)
    pykw = Dict{Symbol,Any}(:mode => String(kw.mode), :use_box_smearing => box, :nthreads => 4)
    engine = fft === nothing ? dmtlib.FDMT : dmtlib.FDMTFFT
    fft === nothing || (pykw[:fractional_delays] = fft)
    if trials isa AbstractVector
        pykw[:dm_grid] = np.asarray(trials)
        return engine(F_MIN, F_MAX, nchans, nsamps, TSAMP; pykw...)
    end
    haskey(kw, :dt_min) && (pykw[:dt_min] = kw.dt_min)
    haskey(kw, :dt_step) && (pykw[:dt_step] = kw.dt_step)
    return engine(F_MIN, F_MAX, nchans, nsamps, TSAMP, trials; pykw...)
end

# Run both on `nblocks` consecutive blocks; return whether the shapes and
# grids agree, and the largest absolute and relative error.
function compare(eng, f, np, nchans, nsamps, nblocks)
    ref_dts = pyconvert(Vector{Int}, eng.dt_grid_final)
    ref_dms = pyconvert(Vector{Float32}, eng.dm_grid_final)
    ok = dts(f) == ref_dts && dms(f) == ref_dms
    ok || println("    trial grids differ: $(length(dts(f))) vs dmt $(length(ref_dts))")
    err, scale = 0.0f0, 0.0f0
    rng = Xoshiro(nchans + nsamps)
    for _ = 1:nblocks
        # x is nsamps × nchans in column-major order: the same memory as
        # dmt's C-order (nchans, nsamps).
        x = randn(rng, Float32, nsamps, nchans)
        ref = permutedims(pyconvert(Matrix{Float32}, eng.execute(np.ascontiguousarray(np.asarray(x).T))))
        y = fastdd(transpose(view(x, :, nchans:-1:1)), f)
        if size(y) != size(ref)
            println("    shape $(size(y)) vs dmt $(size(ref))")
            return false, Inf32, Inf32
        end
        err = max(err, maximum(abs.(y .- ref)))
        scale = max(scale, maximum(abs, ref))
    end
    return ok, err, err / scale
end

function main()
    dmtlib = pyimport("dmtlib")
    np = pyimport("numpy")
    failed = 0
    for (name, band, nchans, nsamps, trials, kw, box, nblocks) in cases()
        eng = dmt_engine(dmtlib, np, band, nchans, nsamps, trials, kw, box)
        f = FDMT(fdmtplan(band..., nchans, nsamps, TSAMP, trials; kw...); box_smearing = box)
        ok, err, _ = compare(eng, f, np, nchans, nsamps, nblocks)
        ok = ok && err == 0
        failed += !ok
        println(rpad(name, 26), "trials=", rpad(ndms(f), 6), "max |Δ| = ", rpad(err, 14),
                ok ? "ok" : "FAIL")
    end
    for (name, band, nchans, nsamps, trials, kw, box, frac, nblocks, tol) in fft_cases()
        eng = dmt_engine(dmtlib, np, band, nchans, nsamps, trials, kw, box; fft = frac)
        f = FDMTFFT(fdmtplan(band..., nchans, nsamps, TSAMP, trials; kw...);
                    box_smearing = box, fractional = frac)
        ok, _, rel = compare(eng, f, np, nchans, nsamps, nblocks)
        ok = ok && rel ≤ tol && output_latency(f) == pyconvert(Int, eng.output_latency)
        failed += !ok
        println(rpad(name, 26), "trials=", rpad(ndms(f), 6), "rel err = ", rpad(Float32(rel), 14),
                ok ? "ok" : "FAIL")
    end
    println(failed == 0 ? "All cases agree with dmt." : "$failed case(s) disagree with dmt.")
    return failed == 0
end

main() || exit(1)

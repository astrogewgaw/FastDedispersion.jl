# Cross-check against dmt's FDMT (https://github.com/pravirkr/dmt).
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
# status 1 if any case disagrees.
using FastDedispersion: FDMT, FDMTPlan, dedisperse, dms, dts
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

function dmt_engine(dmtlib, np, (F_MIN, F_MAX), nchans, nsamps, trials, kw, box)
    pykw = Dict{Symbol,Any}(:mode => String(kw.mode), :use_box_smearing => box, :nthreads => 4)
    if trials isa AbstractVector
        pykw[:dm_grid] = np.asarray(trials)
        return dmtlib.FDMT(F_MIN, F_MAX, nchans, nsamps, TSAMP; pykw...)
    end
    haskey(kw, :dt_min) && (pykw[:dt_min] = kw.dt_min)
    haskey(kw, :dt_step) && (pykw[:dt_step] = kw.dt_step)
    return dmtlib.FDMT(F_MIN, F_MAX, nchans, nsamps, TSAMP, trials; pykw...)
end

function main()
    dmtlib = pyimport("dmtlib")
    np = pyimport("numpy")
    failed = 0
    for (name, band, nchans, nsamps, trials, kw, box, nblocks) in cases()
        eng = dmt_engine(dmtlib, np, band, nchans, nsamps, trials, kw, box)
        f = FDMT(FDMTPlan(band..., nchans, nsamps, TSAMP, trials; kw...); box_smearing = box)

        ref_dts = pyconvert(Vector{Int}, eng.dt_grid_final)
        ref_dms = pyconvert(Vector{Float32}, eng.dm_grid_final)
        ok = dts(f) == ref_dts && dms(f) == ref_dms
        err = 0.0f0
        rng = Xoshiro(nchans + nsamps)
        for _ = 1:nblocks
            # x is nsamps × nchans in column-major order: the same memory as
            # dmt's C-order (nchans, nsamps).
            x = randn(rng, Float32, nsamps, nchans)
            ref = permutedims(pyconvert(Matrix{Float32}, eng.execute(np.ascontiguousarray(np.asarray(x).T))))
            y = dedisperse(f, x)
            if size(y) != size(ref)
                println("    shape $(size(y)) vs dmt $(size(ref))")
                ok = false
                break
            end
            err = max(err, maximum(abs.(y .- ref)))
        end
        ok = ok && err == 0
        failed += !ok
        println(rpad(name, 24), "trials=", rpad(length(ref_dts), 6), "max |Δ| = ", rpad(err, 14),
                ok ? "ok" : "FAIL")
        dts(f) == ref_dts || println("    trial grids differ: $(length(dts(f))) vs dmt $(length(ref_dts))")
    end
    println(failed == 0 ? "All cases agree with dmt." : "$failed case(s) disagree with dmt.")
    return failed == 0
end

main() || exit(1)

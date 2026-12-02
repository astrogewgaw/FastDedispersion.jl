# Usage: julia --project -t <n> benchmark/bench.jl
using FastDedispersion

best(f; n = 3) = (f(); minimum(@elapsed(f()) for _ = 1:n))

function bench(name, nchans, nsamps, f_min, f_max, tsamp, dt_max)
    x = randn(Float32, nsamps, nchans)
    println("$name: $nchans channels × $nsamps samples → $(dt_max + 1) trials, ",
            "$(Threads.nthreads()) thread(s)")
    for mode in (:valid, :full), box in (true, false)
        f = FDMT(FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_max; mode); box_smearing = box)
        out = Matrix{Float32}(undef, output_nsamps(f), ndms(f))
        t = best(() -> dedisperse!(out, f, x))
        println("  FDMT, mode = :$(rpad(mode, 5)) box = $(rpad(box, 5)): ", round(t, digits = 3),
                " s (", round(nsamps * tsamp / t, digits = 1), "× real time)")
    end
end

bench("L band", 1024, 2^16, 1200.0, 1600.0, 6.4e-5, 1500)
bench("P band", 4096, 2^15, 300.0, 500.0, 1.31072e-3, 2000)

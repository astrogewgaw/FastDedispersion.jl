# Usage: julia --project -t <n> benchmark/bench.jl
using FastDedispersion

best(f; n = 3) = (f(); minimum(@elapsed(f()) for _ = 1:n))

function bench(name, nchans, nsamps, f_min, f_max, tsamp, dt_max)
    I = transpose(randn(Float32, nsamps, nchans))   # nf × nt, stored time first
    fₕ, Δf = f_max - (f_max - f_min) / 2nchans, f_max - f_min
    println("$name: $nchans channels × $nsamps samples → $(dt_max + 1) trials, ",
            "$(Threads.nthreads()) thread(s)")
    report(name, t) = println("  ", rpad(name, 38), round(t, digits = 3), " s (",
                              round(nsamps * tsamp / t, digits = 1), "× real time)")
    for mode in (:valid, :full)
        p = FDMTPlan(fₕ, Δf, nchans, tsamp, dt_max; nt = nsamps, mode)
        out = Matrix{Float32}(undef, nsamples(p), ndms(p))
        for box in (true, false)
            f = FDMT(p; box_smearing = box)
            report("FDMT, :$mode, box = $box", best(() -> fastdd!(out, I, f)))
        end
        for frac in (true, false)
            f = FDMTFFT(p; fractional = frac)
            report("FDMT-FFT, :$mode, fractional = $frac", best(() -> fastdd!(out, I, f)))
        end
    end
end

bench("L band", 1024, 2^16, 1200.0, 1600.0, 6.4e-5, 1500)
bench("P band", 4096, 2^15, 300.0, 500.0, 1.31072e-3, 2000)

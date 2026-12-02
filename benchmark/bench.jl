# Usage: julia --project -t <n> benchmark/bench.jl
using FastDedispersion
const FD = FastDedispersion
include(joinpath(@__DIR__, "..", "test", "reference.jl"))

data = open(joinpath(@__DIR__, "..", "test", "data", "frb.fil")) do s
    seek(s, 360)
    reshape(read(s), 128, :)
end
f₀, Δf = 499.21875, 200.0
args = (f₀, f₀ - Δf + 0.5 * (Δf / 128), 1.31072e-3, 900.0, 1100.0)

best(f; n = 3) = (f(); minimum(@elapsed(f()) for _ = 1:n))

function bench(name, x, args; reference = true)
    p = FDMTPlan(size(x)..., args...)
    q = FDMTFFTPlan(size(x)..., args...)
    out = Matrix{Float32}(undef, FD.ndms(p), size(x, 2))
    outT = Matrix{Float32}(undef, size(x, 2), FD.ndms(p))
    println("$name: $(size(x, 1)) channels × $(size(x, 2)) samples → $(FD.ndms(p)) DMs, $(Threads.nthreads()) thread(s)")
    reference && println("  reference (recursive)   : ", round(best(() -> Reference.fastdd_reference(x, args...); n = 1), digits = 3), " s")
    println("  FDMT                    : ", round(best(() -> fdmt!(out, p, x)), digits = 3), " s")
    println("  FDMT (time-major output): ", round(best(() -> fdmt!(outT, p, x; timemajor = true)), digits = 3), " s")
    println("  FDMT-FFT                : ", round(best(() -> fdmt!(out, q, x)), digits = 3), " s")
end

bench("frb.fil", data, args)
bench("synthetic", rand(Float32, 1024, 2^16), (1500.0, 1200.0, 6.4e-5, 0.0, 100.0); reference = false)

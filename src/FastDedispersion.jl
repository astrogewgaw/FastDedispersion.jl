module FastDedispersion

using LinearAlgebra: Adjoint, Transpose

export FDMT, FDMTFFT, FDMTPlan, dms, dts, fastdd, fastdd!, ndms, nsamples, output_latency,
       reset!

include("plan.jl")
include("stream.jl")
include("fdmt.jl")
include("fdmt_fft.jl")
include("transpose.jl")
include("api.jl")

end

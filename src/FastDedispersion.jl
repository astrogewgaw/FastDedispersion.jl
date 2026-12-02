module FastDedispersion

export FDMTFFTPlan, FDMTPlan, dms, fastdd, fastdd_fft, fdmt!

include("dispersion.jl")
include("plan.jl")
include("fdmt.jl")
include("fdmt_fft.jl")

end

# Regenerates assets/example_dmt.png, the DM transform of the simulated FRB in
# test/data/frb.fil (DM 1000 pc/cm³, arrival at 5 s at the top of the band).
#
#   julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
#   julia --project=scripts/plot scripts/plot/plot_example.jl
using CairoMakie
using FastDedispersion

const ROOT = joinpath(@__DIR__, "..", "..")

# The SIGPROC file stores each spectrum of 128 channels from the highest
# frequency down: an nf × nt dynamic spectrum.
raw = open(joinpath(ROOT, "test", "data", "frb.fil")) do s
    seek(s, 360)
    reshape(read(s), 128, :)
end
I = Float32.(raw)
nf, nsamps = size(I)
tsamp = 1.31072e-3

# DMs 900 to 1100, every 0.5. The sweep across 300-500 MHz (29.5 s) is longer
# than the file (26.8 s): stream a block of zeros after it to flush it out.
# The band is 300-500 MHz: channels are centred from 500 - 200 / 2nf MHz down.
plan = FDMTPlan(500.0 - 200.0 / 2nf, 200.0, nf, tsamp, collect(900.0:0.5:1100.0); nt = nsamps)
fdmt = FDMT(plan)
y = vcat(fastdd(I, fdmt), fastdd(zero(I), fdmt))

# Zoom on the bow tie around the peak. Output times are arrival times at the
# bottom of the band (300 MHz).
t = (0:size(y, 1)-1) .* tsamp
ipeak = argmax(y)[1]
window = max(1, ipeak - round(Int, 4 / tsamp)):min(size(y, 1), ipeak + round(Int, 4 / tsamp))

bg, fg = colorant"#231a20", colorant"#8ed18e"
set_theme!(Theme(
    backgroundcolor = bg, textcolor = fg, fontsize = 22,
    Axis = (backgroundcolor = bg, xgridvisible = false, ygridvisible = false,
            bottomspinecolor = fg, topspinecolor = fg, leftspinecolor = fg, rightspinecolor = fg,
            xtickcolor = fg, ytickcolor = fg),
    Colorbar = (tickcolor = fg, spinewidth = 0),
))
fig = Figure(size = (1500, 1500))
ax = Axis(fig[1, 1]; xlabel = "Arrival time at 300 MHz (s)", ylabel = "DM (pc cm⁻³)",
          title = "FastDedispersion.jl: FRB at DM 1000 pc cm⁻³")
hm = heatmap!(ax, t[window], dms(plan), y[window, :]; colormap = :viridis)
Colorbar(fig[1, 2], hm; label = "Box-mean sum over channels")
save(joinpath(ROOT, "assets", "example_dmt.png"), fig; px_per_unit = 1)
println("Peak at DM ", dms(plan)[argmax(y)[2]], ", t = ", t[ipeak], " s")

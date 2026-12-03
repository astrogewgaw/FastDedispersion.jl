# Regenerates assets/frb010724_fastdd.png, from the Lorimer burst in test/data.
#
#   julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
#   julia --project=scripts/plot scripts/plot/plot_example.jl
using CairoMakie
using FastDedispersion

const ROOT = joinpath(@__DIR__, "..", "..")

# FRB 010724, the Lorimer burst: 2 s of Parkes data around the burst. After its
# SIGPROC header come 2000 spectra of 96 channels of 3 MHz, highest first
# (centred at 1516.5 MHz), one every millisecond.
data = read(joinpath(ROOT, "test", "data", "frb010724.fil"))
I = reshape(data[end-96*2000+1:end], 96, :)
fₕ, Δf, δt, dm = 1516.5, 288.0, 1e-3, 375.0

# The style shared by the example plots of every *Dedispersion.jl package.
const FG, BG, INK = colorant"#ebfb73", colorant"#271924", colorant"#80d584"
set_theme!(theme_dark(); fonts = (; regular = "JetBrains Mono Regular", bold = "JetBrains Mono Bold"))
styledaxis(pos; kw...) = Axis(pos; titlealign = :left, titlesize = 22, titlecolor = FG,
    xlabelfont = :bold, ylabelfont = :bold, xlabelsize = 20, ylabelsize = 20,
    xlabelcolor = INK, ylabelcolor = INK, xticklabelcolor = INK, yticklabelcolor = INK,
    backgroundcolor = BG, leftspinevisible = true, rightspinevisible = true,
    topspinevisible = true, bottomspinevisible = true, leftspinecolor = FG,
    rightspinecolor = FG, topspinecolor = FG, bottomspinecolor = FG,
    xgridcolor = (:white, 0.08), ygridcolor = (:white, 0.08), kw...)
styledfigure() = Figure(; size = (750, 500), backgroundcolor = BG)
const COLORMAP = cgrad([BG, INK, FG])

# The DM transform from 275 to 475, zoomed in on the bow tie around the burst.
# Output times are arrival times at the bottom of the band, 1230 MHz.
plan = FDMTPlan(fₕ, Δf, size(I, 1), δt, collect(275.0:1.0:475.0); nt = size(I, 2))
y = fastdd(I, FDMT(plan))
t = (0:size(y, 1)-1) .* δt
ipeak = argmax(y)[1]
window = max(1, ipeak - 250):min(size(y, 1), ipeak + 250)

fig = styledfigure()
ax = styledaxis(fig[1, 1]; title = "FRB 010724, via FastDedispersion.jl",
    xlabel = "Time at 1230 MHz (in s)", ylabel = "DM (in pc cm⁻³)")
hm = heatmap!(ax, t[window], dms(plan), y[window, :]; colormap = COLORMAP)
Colorbar(fig[1, 2], hm; label = "Flux (in arb. units)", labelcolor = INK, labelfont = :bold,
    ticklabelcolor = INK, spinewidth = 0)
save(joinpath(ROOT, "assets", "frb010724_fastdd.png"), fig; px_per_unit = 3)
println("Peak at DM ", dms(plan)[argmax(y)[2]], ", t = ", t[ipeak], " s")

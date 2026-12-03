<div align="center">
<h1><code>FastDedispersion.jl</code></h1>
<h4><i>The fast DM transform, in Julia.</i></h4>
<br/>

![License][license]
![GitHub Stars][stars]
[![Gitmoji Badge][gitmoji_badge]][gitmoji]

<br/>
</div>

<div align="justify">

This package implements the **fast DM transform** (**FDMT**) of [**Zackay and Ofek (2017)**](https://iopscience.iop.org/article/10.3847/1538-4357/835/1/11) in pure Julia, both in the time domain and in the Fourier domain (**FDMT-FFT**). It follows [**`dmt`**][dmt] in its conventions and arithmetic, and gives the same output: bit for bit for the FDMT, and to float rounding for FDMT-FFT. [`scripts/compare_dmt.jl`](./scripts/compare_dmt.jl) checks this against `dmtlib`, which [**`CondaPkg.jl`**][condapkg] builds from source. The package started as a port of [**`pyfdmt`**][pyfdmt], written by [**Vincent Morello**][vincent].

Install it by typing and running:

```bash
] add FastDedispersion
```

in the Julia REPL.

## Usage

```julia
using FastDedispersion

# I: an nf × nt dynamic spectrum, with the highest frequency channel first.
# fₕ: centre of the highest channel (MHz), Δf: total bandwidth (MHz),
# δt: sampling time (s), and the trial DMs dms (pc cm⁻³).
y = fastdd(I, fₕ, Δf, δt, dms)     # one column per DM

# For blocks of nt samples, build the plan and the engine once.
plan = FDMTPlan(fₕ, Δf, nf, δt, dms; nt)
fdmt = FDMT(plan)
y = fastdd(I, fdmt)                # nsamples(plan) × ndms(plan)
fastdd!(y, I, fdmt)                # without allocating
dms(plan)                          # the DM of each column of y
```

These conventions are shared with [**`DirectDedispersion.jl`**](https://github.com/astrogewgaw/DirectDedispersion.jl) and its sibling packages. Each channel's samples are read as a contiguous series, so `I` is copied to a time-first layout first, unless it is a lazy transpose of time-first `nt × nf` data, `transpose(It)`, which is used as is.

Output sample `t` refers to the arrival time at the bottom of the band. Each DM is mapped to its nearest delay trial (in samples across the band), and `dts(plan)` gives the trials; the trials can also be given as `dt_max`, for `dt_min:dt_step:dt_max` (via the `dt_min` and `dt_step` keywords), or any vector of integer delays. Negative trials work too. The keyword `mode` of the plan sets how the edges of a block are treated, as in `dmt`:

- `:valid` (the default) gives `nt` outputs per block, and keeps history between calls. A stream processed block by block gives the same output as a single call on the whole stream. Call `reset!(fdmt)` to start a new stream.
- `:full` gives the transform of the block alone, zero outside it, with `nt + maximum(abs, dts(plan))` outputs.
- `:roll` treats the block as periodic.

`FDMT(plan; box_smearing = true)` makes each channel contribute the mean of its box of `|dt| + 1` samples, a matched filter for the smearing within a channel. Turn it off to keep white noise white, as periodicity searches need.

### FDMT in the Fourier domain

`FDMTFFT(plan)` runs the same tree on the spectra of the channels' time series, as `dmt`'s FDMTFFT does. Each shift-and-add becomes a multiply-add with a phase ramp, and long blocks are transformed in overlap-save segments. By default every merge delays its upper sub-band by a fractional (least-squares) shift, which is band-limited interpolation, instead of a whole number of samples. In `:valid` mode the output then lags the input by `output_latency(engine)` (64) samples. With `fractional = false`, the result equals the FDMT's. This engine is slower than `FDMT`.

### Performance

Start Julia with `-t auto` to use threads. [`benchmark/bench.jl`](./benchmark/bench.jl) times both engines. As in `dmt`, the bottom levels of the tree run one channel group at a time in cache, in time tiles in `:valid` mode (`FDMT(plan; fuse = :auto)` picks the depth with `dmt`'s rule). Levels written to main memory use non-temporal stores. On a laptop (Ryzen 5 220), 1024 channels × 65536 samples to 1501 trials in `:valid` mode take 0.24 s on one core (`dmt`: 0.25 s) and 0.14 s on six (`dmt`: 0.16 s). `FDMTFFT` runs the whole tree one tile of 16 frequency bins at a time in cache, as `dmt` does: the same block takes 0.58 s on one core (`dmt`: 0.53 s) and 0.37 s on six (`dmt`: 0.28 s). Its FFTs are planned with `FFTW.MEASURE` by default, which takes a few seconds per transform length (once per session); pass `flags = FFTW.ESTIMATE` to build engines quickly.

## Example

Here is the DM transform of **FRB 010724**, the [**Lorimer burst**](https://doi.org/10.1126/science.1147532), made with `FDMT` from 275 to 475 pc cm$^{-3}$ and zoomed in on the bow tie around the burst. Times are arrival times at the bottom of the band, 1230 MHz: the burst reaches 1516.5 MHz 0.689 s in, and 1230 MHz about 0.35 s later:

<br/>

![Plot: DM transform of FRB 010724 via FastDedispersion.jl](./assets/frb010724_fastdd.png)

The data are 2 seconds around the burst from beam 7 of the Parkes multibeam receiver, which recorded 96 channels of 3 MHz, from 1230 to 1518 MHz, with 1-bit samples every millisecond. The burst saturated the digitisers in beam 6, the brightest, so beam 7 is used instead. The data come from the [**Parkes archival FRB data**](https://dmc.datacentral.org.au/dataset/parkes-frbs-archival-data) released by Evan Keane, and are included in this package, whose tests also run on them, as a SIGPROC filterbank file [**here**](./test/data/frb010724.fil):

```julia
using FastDedispersion

# Skip the SIGPROC header: the data are 2000 samples of 96 8-bit channels.
data = read("test/data/frb010724.fil")
I = reshape(data[end-96*2000+1:end], 96, :)
plan = FDMTPlan(1516.5, 288.0, 96, 1e-3, collect(275.0:1.0:475.0); nt = size(I, 2))
y = fastdd(I, FDMT(plan))                          # one column per DM
```

The plot can be made again with [**this script**](./scripts/plot/plot_example.jl):

```bash
julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/plot scripts/plot/plot_example.jl
```

</div>

[gitmoji]: https://gitmoji.dev
[vincent]: https://github.com/v-morello
[presto]: https://github.com/scottransom/presto
[pyfdmt]: https://bitbucket.org/vmorello/pyfdmt
[fdmtjl]: https://github.com/kiranshila/FastDMTransform.jl
[dmt]: https://github.com/pravirkr/dmt
[condapkg]: https://github.com/JuliaPy/CondaPkg.jl
[gitmoji_badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[stars]: https://img.shields.io/github/stars/astrogewgaw/FastDedispersion.jl?style=for-the-badge
[license]: https://img.shields.io/github/license/astrogewgaw/FastDedispersion.jl?style=for-the-badge

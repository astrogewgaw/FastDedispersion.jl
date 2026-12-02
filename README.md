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

This package implements the **fast DM transform** (**FDMT**), as described in [**Zackay and Ofek (2017)**](https://iopscience.iop.org/article/10.3847/1538-4357/835/1/11), in pure Julia. It started as a port of [**`pyfdmt`**][pyfdmt], written by [**Vincent Morello**][vincent], and produces the same output. The implementation is now organised like [**`dmt`**][dmt]: the tree of sub-bands is planned once, with every shift and row lookup precomputed, and then executed level by level over two preallocated, time-contiguous buffers, with each level threaded across its rows.

Install it by typing and running:

```bash
] add FastDedispersion
```

in the Julia REPL.

## Usage

```julia
using FastDedispersion

# I: nf × nt dynamic spectrum, highest frequency first (any real element type).
dmt = fastdd(I, fₕ, fₗ, δt, dm₀, dmₙ)          # ndm × nt
```

To process many blocks of the same shape, plan once and reuse the plan:

```julia
plan = FDMTPlan(nf, nt, fₕ, fₗ, δt, dm₀, dmₙ)  # keywords: T, mode, split
out = Matrix{Float32}(undef, length(dms(plan)), nt)
fdmt!(out, plan, I)                         # allocation-free
dms(plan)                                   # the DM of each row of `out`
```

Pass `timemajor = true` to `fdmt!` (with an `nt × ndm` output) to skip the final transpose. Keywords:

- `mode = :roll` (the default) wraps delayed samples around the block, as `circshift` does. `mode = :nowrap` drops them.
- `split = :pyfdmt` (the default) splits each sub-band at the mean of `f⁻²`, as `pyfdmt` does. `split = :channel` halves it by channel count.
- `T = Float32` sets the accumulator type.

Start Julia with `-t auto` to use threads. The transform is limited by memory bandwidth, so threads help most on machines with several memory channels.

### FDMT in the Fourier domain

`fastdd_fft` and `FDMTFFTPlan` run the same tree on the spectra of the channels' time series. Each shift-and-add becomes a multiply-add with a phase ramp, and each output row goes through an inverse FFT. With the default whole-sample shifts, the result equals that of `fastdd` to within roundoff. `fractional = true` uses sub-sample shifts that align the mean timing errors of the two sub-bands at each merge. These do not improve S/N on their own, because most of the remaining error comes from each sub-band's DM row being rounded to a whole-sample delay. This engine is slower than `fastdd`; it is there for sub-sample delays, not speed. With `mode = :nowrap`, the time series are zero-padded to avoid wrap-around.

Here is an example of the DM transform, obtained via `FastDedispersion.jl`, from 30 seconds of simulated FRB data. The FRB has a DM of 1000 pc cm $^{-3}$, and an arrival time of 5 seconds, and was dedispersed from 900 to 1100 pc cm $^{-3}$. Note that the plot is zoomed-in, so that we may easily see the expected bow-tie pattern:

<br/>

![Plot: Example dedispersed time series via FastDedispersion.jl](./assets/example_dmt.png)

The simulation was carried out using the [**`simulateSearch`**](https://bitbucket.csiro.au/projects/PSRSOFT/repos/simulatesearch/browse) library. The corresponding data file, in the SIGPROC filterbank format, is included in this package as a part of its testing suite [**here**](./test/data/frb.fil).

</div>

[gitmoji]: https://gitmoji.dev
[vincent]: https://github.com/v-morello
[presto]: https://github.com/scottransom/presto
[pyfdmt]: https://bitbucket.org/vmorello/pyfdmt
[fdmtjl]: https://github.com/kiranshila/FastDMTransform.jl
[dmt]: https://github.com/pravirkr/dmt
[gitmoji_badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[stars]: https://img.shields.io/github/stars/astrogewgaw/FastDedispersion.jl?style=for-the-badge
[license]: https://img.shields.io/github/license/astrogewgaw/FastDedispersion.jl?style=for-the-badge

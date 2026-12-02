#=
Explicit SIMD kernels, written as LLVM IR.

Streaming (non-temporal) stores, as dmt's `fdmt_stream_add`: a level that
goes to main memory is written without first reading every destination line
into the cache (read-for-ownership), which saves a quarter of the memory
traffic of a merge. Levels that stay in cache (the fused groups' scratch)
use ordinary stores.

The complex tile kernels of FDMT-FFT, as dmt's `fdmt_fft_cpu_kernels.hpp`: one
tile of 16 bins in split layout (16 real parts, then 16 imaginary parts) per
call, straight-line vector code with no loop and no aliasing checks.
=#

const PTR8 = Base.libllvm_version ≥ v"16" ? "ptr" : "<8 x float>*"

# out[0:7] = a[0:7] + b[0:7], `out` 32-byte aligned and stored non-temporally.
const NTADD_IR = """
define void @entry(i64 %o, i64 %a, i64 %b) #0 {
  %po = inttoptr i64 %o to $PTR8
  %pa = inttoptr i64 %a to $PTR8
  %pb = inttoptr i64 %b to $PTR8
  %va = load <8 x float>, $PTR8 %pa, align 4
  %vb = load <8 x float>, $PTR8 %pb, align 4
  %s = fadd <8 x float> %va, %vb
  store <8 x float> %s, $PTR8 %po, align 32, !nontemporal !0
  ret void
}
attributes #0 = { alwaysinline }
!0 = !{i32 1}
"""

@inline ntadd8(o::Ptr{Float32}, a::Ptr{Float32}, b::Ptr{Float32}) =
    Base.llvmcall((NTADD_IR, "entry"), Cvoid, Tuple{UInt64,UInt64,UInt64},
                  UInt64(o), UInt64(a), UInt64(b))

# out[0:7] = a[0:7], `out` 32-byte aligned and stored non-temporally.
const NTCOPY_IR = """
define void @entry(i64 %o, i64 %a) #0 {
  %po = inttoptr i64 %o to $PTR8
  %pa = inttoptr i64 %a to $PTR8
  %va = load <8 x float>, $PTR8 %pa, align 4
  store <8 x float> %va, $PTR8 %po, align 32, !nontemporal !0
  ret void
}
attributes #0 = { alwaysinline }
!0 = !{i32 1}
"""

@inline ntcopy8(o::Ptr{Float32}, a::Ptr{Float32}) =
    Base.llvmcall((NTCOPY_IR, "entry"), Cvoid, Tuple{UInt64,UInt64}, UInt64(o), UInt64(a))

# dst[o + k] = src[a + k] for k = 1:n, streamed.
function streamcopy!(dst::Vector{Float32}, o, src::Vector{Float32}, a, n)
    GC.@preserve dst src begin
        po, pa = pointer(dst, o + 1), pointer(src, a + 1)
        k = 0
        while k < n && (UInt(po) + 4k) % 32 != 0
            @inbounds dst[o+k+1] = src[a+k+1]
            k += 1
        end
        while k + 8 ≤ n
            ntcopy8(po + 4k, pa + 4k)
            k += 8
        end
        while k < n
            @inbounds dst[o+k+1] = src[a+k+1]
            k += 1
        end
    end
    return nothing
end

# Orders the non-temporal stores before any later access (dmt's
# `stream_fence`): call it before another thread may read them.
@inline streamfence() = Base.llvmcall("fence seq_cst\nret void", Cvoid, Tuple{})

# dst[o + k] = src[a + k] + src[b + k] for k = 1:n, streamed or not.
@inline function addrange!(dst, o, src, a, b, n, ::Val{false})
    @inbounds @simd for k = 1:n
        dst[o+k] = src[a+k] + src[b+k]
    end
end

@inline function addrange!(dst, o, src, a, b, n, ::Val{true})
    if !(dst isa Vector{Float32} && src isa Vector{Float32})
        return addrange!(dst, o, src, a, b, n, Val(false))
    end
    GC.@preserve dst src begin
        po, ps = pointer(dst, o + 1), pointer(src)
        # Plain stores up to the first 32-byte boundary of the output.
        k = 0
        while k < n && (UInt(po) + 4k) % 32 != 0
            @inbounds dst[o+k+1] = src[a+k+1] + src[b+k+1]
            k += 1
        end
        pa, pb = ps + 4a, ps + 4b
        while k + 8 ≤ n
            ntadd8(po + 4k, pa + 4k, pb + 4k)
            k += 8
        end
        while k < n
            @inbounds dst[o+k+1] = src[a+k+1] + src[b+k+1]
            k += 1
        end
    end
    streamfence()
    return nothing
end

# ---- complex tiles of 16 bins (FDMT-FFT) ----

const PTR16 = Base.libllvm_version ≥ v"16" ? "ptr" : "<16 x float>*"

# IR of a kernel over `ins` input tiles (each an (re, im) address pair) and
# one output tile, with `scalars` float arguments, and a body computing %or
# and %oi from the loaded %<name>r / %<name>i vectors.
function tile_ir(ins, scalars, body)
    args = join(vcat(["i64 %$(x)$(c)" for x in vcat("o", ins) for c in ("r", "i")],
                     ["float %$(x)" for x in scalars]), ", ")
    loads = join(["""
  %p$(x)$(c) = inttoptr i64 %$(x)$(c) to $PTR16
  %$(x)$(c)v = load <16 x float>, $PTR16 %p$(x)$(c), align 4""" for x in ins for c in ("r", "i")])
    splats = join(["""
  %$(x)1 = insertelement <16 x float> undef, float %$(x), i32 0
  %$(x)v = shufflevector <16 x float> %$(x)1, <16 x float> undef, <16 x i32> zeroinitializer""" for x in scalars])
    return """
define void @entry($args) #0 {$loads$splats
$body
  %por = inttoptr i64 %or to $PTR16
  %poi = inttoptr i64 %oi to $PTR16
  store <16 x float> %outr, $PTR16 %por, align 4
  store <16 x float> %outi, $PTR16 %poi, align 4
  ret void
}
attributes #0 = { alwaysinline }
"""
end

# (a + i b)(c + i d) into %<n>r, %<n>i, as in the Julia kernels.
cmulir(n, a, b, c, d) = """
  %$(n)1 = fmul <16 x float> %$(a), %$(c)
  %$(n)2 = fmul <16 x float> %$(b), %$(d)
  %$(n)r = fsub <16 x float> %$(n)1, %$(n)2
  %$(n)3 = fmul <16 x float> %$(a), %$(d)
  %$(n)4 = fmul <16 x float> %$(b), %$(c)
  %$(n)i = fadd <16 x float> %$(n)3, %$(n)4"""

# out = x ⋅ w
const CMUL_IR = tile_ir(["x", "w"], String[], cmulir("m", "xrv", "xiv", "wrv", "wiv") * """
  %outr = fadd <16 x float> %mr, zeroinitializer
  %outi = fadd <16 x float> %mi, zeroinitializer""")

# out = r + h ⋅ p
const CMADD_IR = tile_ir(["r", "h", "p"], String[], cmulir("m", "hrv", "hiv", "prv", "piv") * """
  %outr = fadd <16 x float> %rrv, %mr
  %outi = fadd <16 x float> %riv, %mi""")

# out = r + h ⋅ (a ⋅ w), the phasors from the anchor a = ar + i ai
const CMADDFRAC_IR = tile_ir(["r", "h", "w"], ["ar", "ai"],
    cmulir("q", "arv", "aiv", "wrv", "wiv") * cmulir("m", "hrv", "hiv", "qr", "qi") * """
  %outr = fadd <16 x float> %rrv, %mr
  %outi = fadd <16 x float> %riv, %mi""")

# out = x ⋅ v + (y ⋅ u) ⋅ p: a level-1 merge from two spectra and windows
const CMADDL1_IR = tile_ir(["x", "v", "y", "u", "p"], String[],
    cmulir("t", "xrv", "xiv", "vrv", "viv") * cmulir("h", "yrv", "yiv", "urv", "uiv") *
    cmulir("m", "hr", "hi", "prv", "piv") * """
  %outr = fadd <16 x float> %tr, %mr
  %outi = fadd <16 x float> %ti, %mi""")

const I64 = UInt64

# Addresses of the (re, im) halves of the tile at offset `o` of `v`.
@inline reim(v::Vector{Float32}, o) = (p = I64(pointer(v)) + 4o; (p, p + 64))

@inline function tile_cmul!(out, o, x, xo, w, wo)
    GC.@preserve out x w Base.llvmcall((CMUL_IR, "entry"), Cvoid, NTuple{6,I64},
                                       reim(out, o)..., reim(x, xo)..., reim(w, wo)...)
end

@inline function tile_cmadd!(out, o, r, ro, h, ho, p, po)
    GC.@preserve out r h p Base.llvmcall((CMADD_IR, "entry"), Cvoid, NTuple{8,I64},
                                         reim(out, o)..., reim(r, ro)..., reim(h, ho)..., reim(p, po)...)
end

@inline function tile_cmaddfrac!(out, o, r, ro, h, ho, w, wo, ar::Float32, ai::Float32)
    GC.@preserve out r h w Base.llvmcall((CMADDFRAC_IR, "entry"), Cvoid,
                                         Tuple{I64,I64,I64,I64,I64,I64,I64,I64,Float32,Float32},
                                         reim(out, o)..., reim(r, ro)..., reim(h, ho)..., reim(w, wo)...,
                                         ar, ai)
end

@inline function tile_cmaddl1!(out, o, x, xo, v, vo, y, yo, u, uo, p, po)
    GC.@preserve out x v y u p Base.llvmcall((CMADDL1_IR, "entry"), Cvoid, NTuple{12,I64},
                                             reim(out, o)..., reim(x, xo)..., reim(v, vo)...,
                                             reim(y, yo)..., reim(u, uo)..., reim(p, po)...)
end

# 16 interleaved complex values at address z → split re/im halves at `re`
# and `re + 64` (64-byte aligned), stored non-temporally.
const PTR32 = Base.libllvm_version ≥ v"16" ? "ptr" : "<32 x float>*"
const SPLITNT_IR = """
define void @entry(i64 %z, i64 %re) #0 {
  %pz = inttoptr i64 %z to $PTR32
  %v = load <32 x float>, $PTR32 %pz, align 4
  %r = shufflevector <32 x float> %v, <32 x float> undef, <16 x i32> <i32 0, i32 2, i32 4, i32 6, i32 8, i32 10, i32 12, i32 14, i32 16, i32 18, i32 20, i32 22, i32 24, i32 26, i32 28, i32 30>
  %i = shufflevector <32 x float> %v, <32 x float> undef, <16 x i32> <i32 1, i32 3, i32 5, i32 7, i32 9, i32 11, i32 13, i32 15, i32 17, i32 19, i32 21, i32 23, i32 25, i32 27, i32 29, i32 31>
  %im = add i64 %re, 64
  %pr = inttoptr i64 %re to $PTR16
  %pi = inttoptr i64 %im to $PTR16
  store <16 x float> %r, $PTR16 %pr, align 64, !nontemporal !0
  store <16 x float> %i, $PTR16 %pi, align 64, !nontemporal !0
  ret void
}
attributes #0 = { alwaysinline }
!0 = !{i32 1}
"""

@inline function tile_splitnt!(dst::Vector{Float32}, o, z::Matrix{ComplexF32}, k, b)
    GC.@preserve dst z Base.llvmcall((SPLITNT_IR, "entry"), Cvoid, Tuple{I64,I64},
                                     I64(pointer(z, (b - 1) * size(z, 1) + k)),
                                     I64(pointer(dst)) + 4o)
end

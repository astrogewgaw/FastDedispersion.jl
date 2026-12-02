#=
Streaming (non-temporal) stores, as dmt's `fdmt_stream_add`: a level that
goes to main memory is written without first reading every destination line
into the cache (read-for-ownership), which saves a quarter of the memory
traffic of a merge. Levels that stay in cache (the fused groups' scratch)
use ordinary stores.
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

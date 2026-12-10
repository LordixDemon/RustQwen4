#include "api.h"
#include "common.cuh"

extern "C" int q4_cuda_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

extern "C" int q4_cuda_set_device(int dev) {
    return (int)cudaSetDevice(dev);
}

extern "C" int q4_cuda_device_sync(void) {
    return (int)cudaDeviceSynchronize();
}

extern "C" int q4_cuda_enable_p2p(int dev0, int dev1) {
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, dev0, dev1);
    cudaDeviceCanAccessPeer(&can10, dev1, dev0);
    if (!can01 || !can10) return -1;
    cudaError_t e;
    cudaSetDevice(dev0);
    e = cudaDeviceEnablePeerAccess(dev1, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return (int)e;
    cudaSetDevice(dev1);
    e = cudaDeviceEnablePeerAccess(dev0, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return (int)e;
    cudaGetLastError();
    return 0;
}

extern "C" void* q4_cuda_malloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

extern "C" void q4_cuda_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

extern "C" void* q4_cuda_malloc_host(size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) return nullptr;
    return p;
}

extern "C" void q4_cuda_free_host(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

extern "C" void* q4_cuda_malloc_host_mapped(size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) return nullptr;
    void* dev_p = nullptr;
    if (cudaHostGetDevicePointer(&dev_p, p, 0) != cudaSuccess || dev_p != p) {
        cudaFreeHost(p);
        return nullptr;
    }
    return p;
}

extern "C" void* q4_cuda_stream_create(void) {
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    return (void*)s;
}

extern "C" void q4_cuda_stream_destroy(void* stream) {
    if (stream) cudaStreamDestroy((cudaStream_t)stream);
}

extern "C" int q4_cuda_stream_sync(void* stream) {
    return (int)cudaStreamSynchronize((cudaStream_t)stream);
}

extern "C" int q4_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream);
}

extern "C" int q4_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
}

extern "C" int q4_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
}

extern "C" int q4_cuda_memset_async(void* dst, int val, size_t bytes, void* stream) {
    return (int)cudaMemsetAsync(dst, val, bytes, (cudaStream_t)stream);
}

extern "C" void* q4_cuda_graph_begin(void* stream) {
    cudaError_t e = cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeRelaxed);
    return (e == cudaSuccess) ? (void*)1 : nullptr;
}

extern "C" void* q4_cuda_graph_end(void* stream) {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture((cudaStream_t)stream, &graph) != cudaSuccess) return nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return nullptr;
    }
    cudaGraphDestroy(graph);
    return (void*)exec;
}

extern "C" int q4_cuda_graph_launch(void* graph_exec, void* stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream);
}

extern "C" void* q4_cuda_event_create(void) {
    cudaEvent_t ev = nullptr;
    if (cudaEventCreate(&ev) != cudaSuccess) return nullptr;
    return (void*)ev;
}

extern "C" void q4_cuda_event_destroy(void* ev) {
    if (ev) cudaEventDestroy((cudaEvent_t)ev);
}

extern "C" int q4_cuda_event_record(void* ev, void* stream) {
    return (int)cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)stream);
}

extern "C" float q4_cuda_event_elapsed_ms(void* start_ev, void* end_ev) {
    float ms = 0.0f;
    cudaEventSynchronize((cudaEvent_t)end_ev);
    if (cudaEventElapsedTime(&ms, (cudaEvent_t)start_ev, (cudaEvent_t)end_ev) != cudaSuccess) return -1.0f;
    return ms;
}

extern "C" int q4_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return (int)cudaMemGetInfo(free_bytes, total_bytes);
}

extern "C" void q4_cuda_graph_destroy(void* graph_exec) {
    if (graph_exec) cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

static __device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

static __device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(addr), "r"(val) : "memory");
}

static __device__ __forceinline__ float4 ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

static __device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__global__ void p2p_allreduce_pingpong_f32_kernel(
    float* __restrict__ local_buf,
    uint32_t* __restrict__ local_ctrl,
    uint32_t* __restrict__ peer_ctrl,
    uint32_t* __restrict__ seq_counter,
    int n_elems)
{
    constexpr int TILE = 8192;
    int tid = threadIdx.x;

    for (int base = 0; base < n_elems; base += TILE) {
        int count = n_elems - base;
        if (count > TILE) count = TILE;

        __shared__ uint32_t s_step;
        if (tid == 0) {
            uint32_t step = *seq_counter + 1u;
            *seq_counter = step;
            s_step = step;
        }
        __syncthreads();
        uint32_t step = s_step;
        int slot = (int)(step & 1u);

        float* peer_slot = reinterpret_cast<float*>(peer_ctrl + 64) + slot * TILE;
        const float* my_recv_slot = reinterpret_cast<const float*>(local_ctrl + 64) + slot * TILE;

        int count4 = count >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(local_buf + base);
        float4* dst_peer4 = reinterpret_cast<float4*>(peer_slot);
        for (int i = tid; i < count4; i += blockDim.x) {
            dst_peer4[i] = src4[i];
        }
        for (int i = (count4 << 2) + tid; i < count; i += blockDim.x) {
            peer_slot[i] = local_buf[base + i];
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_ctrl, step);
            while (ld_acquire_sys_u32(local_ctrl) < step) {}
        }
        __syncthreads();

        const float4* recv4 = reinterpret_cast<const float4*>(my_recv_slot);
        float4* loc4 = reinterpret_cast<float4*>(local_buf + base);
        for (int i = tid; i < count4; i += blockDim.x) {
            float4 a = loc4[i];
            float4 b = ld_cg_f4(&recv4[i]);
            loc4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
        for (int i = (count4 << 2) + tid; i < count; i += blockDim.x) {
            local_buf[base + i] += ld_cg_f32(&my_recv_slot[i]);
        }
        __syncthreads();
    }
}

extern "C" void q4_p2p_allreduce_f32(
    float* local_buf,
    float* /*peer_buf*/,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int n_elems,
    int /*rank*/,
    void* stream)
{
    p2p_allreduce_pingpong_f32_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        local_buf, local_flag, peer_flag, seq_counter, n_elems);
}

static __device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}

static __device__ __forceinline__ uint4 pack_f4x2_to_bf16x8(float4 a, float4 b) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    out.z = *reinterpret_cast<const uint32_t*>(&p2);
    out.w = *reinterpret_cast<const uint32_t*>(&p3);
    return out;
}

static __device__ __forceinline__ void unpack_bf16x8_to_f4x2(uint4 p, float4& a, float4& b) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.w));
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// Fused Single-Phase BF16 BAR1 Ping-Pong P2P AllReduce + HC Combine!
// Halves PCIe BAR1 payload (8 KB -> 4 KB for T=1!), keeps exact FP32 local residual in registers,
// precomputes 2*sigmoid(inject) ONCE per token, and handles up to 256 tokens (1 MiB) in ONE single P2P sync!
__global__ void p2p_allreduce_hc_combine_bf16_kernel(
    float* __restrict__ local_buf,
    float* __restrict__ res_hc,
    const float* __restrict__ inject,
    uint32_t* __restrict__ local_ctrl,
    uint32_t* __restrict__ peer_ctrl,
    uint32_t* __restrict__ seq_counter,
    int n_embd,
    int hc,
    int n_tokens)
{
    // 2 MiB + 4 KiB p2p_flag = 256B header + 2 ping-pong slots x 1 MiB -> 524288 BF16 elems = 256 tokens per single P2P sync!
    constexpr int TILE = 524288;
    int tid = threadIdx.x;
    int n_elems = n_tokens * n_embd;
    int n_embd4 = n_embd >> 2;

    // Ultra-fast T=1, n_embd=2048, hc=4 register-resident path (1 single 128-bit BAR1 write/thread!)
    if (n_tokens == 1 && n_embd == 2048 && hc == 4) {
        __shared__ uint32_t s_step;
        __shared__ float s_w[4];
        if (tid == 0) {
            uint32_t step = *seq_counter + 1u;
            *seq_counter = step;
            s_step = step;
        }
        if (tid < 4) {
            s_w[tid] = 2.0f * sigmoid_f(inject[tid]);
        }
        // Read local_buf ONCE into registers (8 floats/thread) and pack to 1 uint4 (8 BF16s = 16B)!
        const float4* src4 = reinterpret_cast<const float4*>(local_buf);
        float4 a0 = src4[tid * 2];
        float4 a1 = src4[tid * 2 + 1];
        uint4 packed = pack_f4x2_to_bf16x8(a0, a1);
        __syncthreads();

        uint32_t step = s_step;
        int slot = (int)(step & 1u);
        uint4* peer_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(peer_ctrl + 64) + (size_t)slot * TILE);
        const uint4* recv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(local_ctrl + 64) + (size_t)slot * TILE);

        peer_u4[tid] = packed; // ONE 128-bit coalesced BAR1 write (4 KB total across all 256 threads!)
        __syncthreads();

        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_ctrl, step);
            while (ld_acquire_sys_u32(local_ctrl) < step) {}
        }
        __syncthreads();

        uint4 bp = ld_cg_u4(&recv_u4[tid]);
        float4 b0, b1;
        unpack_bf16x8_to_f4x2(bp, b0, b1);
        float4 s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
        float4 s1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

        float4* res4 = reinterpret_cast<float4*>(res_hc);
        int d0 = tid * 2;
        int d1 = d0 + 1;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float w = s_w[c];
            float4* rc = res4 + (int64_t)c * 512;
            float4 r0 = rc[d0];
            float4 r1 = rc[d1];
            rc[d0] = make_float4(fmaf(s0.x, w, r0.x), fmaf(s0.y, w, r0.y), fmaf(s0.z, w, r0.z), fmaf(s0.w, w, r0.w));
            rc[d1] = make_float4(fmaf(s1.x, w, r1.x), fmaf(s1.y, w, r1.y), fmaf(s1.z, w, r1.z), fmaf(s1.w, w, r1.w));
        }
        return;
    }

    // Multi-token path (MTP verify T=2..4 and prefill T=8..256 -> ALL <=256 tokens in ONE single P2P sync!)
    __shared__ float s_w_batch[1024]; // up to 256 tokens * 4 hc streams = 1024 floats (4 KiB)
    bool use_smem_w = (n_tokens * hc <= 1024);
    if (use_smem_w) {
        for (int idx = tid; idx < n_tokens * hc; idx += blockDim.x) {
            s_w_batch[idx] = 2.0f * sigmoid_f(inject[idx]);
        }
    }

    for (int base = 0; base < n_elems; base += TILE) {
        int count = n_elems - base;
        if (count > TILE) count = TILE;

        __shared__ uint32_t s_step;
        if (tid == 0) {
            uint32_t step = *seq_counter + 1u;
            *seq_counter = step;
            s_step = step;
        }
        __syncthreads();
        uint32_t step = s_step;
        int slot = (int)(step & 1u);

        uint4* peer_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(peer_ctrl + 64) + (size_t)slot * TILE);
        const uint4* recv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(local_ctrl + 64) + (size_t)slot * TILE);

        int count8 = count >> 3;
        const float4* src4 = reinterpret_cast<const float4*>(local_buf + base);
        for (int i = tid; i < count8; i += blockDim.x) {
            peer_u4[i] = pack_f4x2_to_bf16x8(src4[i * 2], src4[i * 2 + 1]);
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_ctrl, step);
            while (ld_acquire_sys_u32(local_ctrl) < step) {}
        }
        __syncthreads();

        int base4 = base >> 2;
        float4* res4 = reinterpret_cast<float4*>(res_hc);
        for (int i = tid; i < count8; i += blockDim.x) {
            float4 a0 = src4[i * 2];
            float4 a1 = src4[i * 2 + 1];
            float4 b0, b1;
            unpack_bf16x8_to_f4x2(ld_cg_u4(&recv_u4[i]), b0, b1);
            float4 s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
            float4 s1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

            int g4_0 = base4 + i * 2;
            int tok = g4_0 / n_embd4;
            int d4  = g4_0 - tok * n_embd4;
            float4* rbase = res4 + (int64_t)tok * hc * n_embd4 + d4;
            #pragma unroll 4
            for (int c = 0; c < hc; ++c) {
                float w = use_smem_w ? s_w_batch[tok * hc + c] : (2.0f * sigmoid_f(inject[(int64_t)tok * hc + c]));
                float4* rc = rbase + (int64_t)c * n_embd4;
                float4 r0 = rc[0];
                float4 r1 = rc[1];
                rc[0] = make_float4(fmaf(s0.x, w, r0.x), fmaf(s0.y, w, r0.y), fmaf(s0.z, w, r0.z), fmaf(s0.w, w, r0.w));
                rc[1] = make_float4(fmaf(s1.x, w, r1.x), fmaf(s1.y, w, r1.y), fmaf(s1.z, w, r1.z), fmaf(s1.w, w, r1.w));
            }
        }
        __syncthreads();
    }
}

// Lightweight BF16 BAR1 P2P AllReduce in-place on local_buf (ZERO res_hc traffic on 1 SM!).
// Paired with multi-CTA q4_hc_combine_and_rms_norm so all 128 SMs perform Combine+RMSNorm+Q8_1 in parallel!
__global__ void p2p_allreduce_bf16_inplace_kernel(
    float* __restrict__ local_buf,
    uint32_t* __restrict__ local_ctrl,
    uint32_t* __restrict__ peer_ctrl,
    uint32_t* __restrict__ seq_counter,
    int n_elems)
{
    constexpr int TILE = 524288;
    int tid = threadIdx.x;
    for (int base = 0; base < n_elems; base += TILE) {
        int count = n_elems - base;
        if (count > TILE) count = TILE;
        __shared__ uint32_t s_step;
        if (tid == 0) {
            uint32_t step = *seq_counter + 1u;
            *seq_counter = step;
            s_step = step;
        }
        __syncthreads();
        uint32_t step = s_step;
        int slot = (int)(step & 1u);
        uint4* peer_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(peer_ctrl + 64) + (size_t)slot * TILE);
        const uint4* recv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(local_ctrl + 64) + (size_t)slot * TILE);

        int count8 = count >> 3;
        float4* buf4 = reinterpret_cast<float4*>(local_buf + base);
        for (int i = tid; i < count8; i += blockDim.x) {
            peer_u4[i] = pack_f4x2_to_bf16x8(buf4[i * 2], buf4[i * 2 + 1]);
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_ctrl, step);
            while (ld_acquire_sys_u32(local_ctrl) < step) {}
        }
        __syncthreads();

        for (int i = tid; i < count8; i += blockDim.x) {
            float4 a0 = buf4[i * 2];
            float4 a1 = buf4[i * 2 + 1];
            float4 b0, b1;
            unpack_bf16x8_to_f4x2(ld_cg_u4(&recv_u4[i]), b0, b1);
            buf4[i * 2]     = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
            buf4[i * 2 + 1] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
        }
        __syncthreads();
    }
}

extern "C" void q4_p2p_allreduce_hc_combine_f32(
    float* local_buf,
    float* res_hc,
    const float* inject,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int n_embd,
    int hc,
    int n_tokens,
    void* stream)
{
    if (n_tokens >= 16 && (n_embd & 7) == 0) {
        p2p_allreduce_bf16_inplace_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(
            local_buf, local_flag, peer_flag, seq_counter, n_tokens * n_embd);
        q4_hc_combine(res_hc, local_buf, inject, n_embd, hc, n_tokens, stream);
        return;
    }
    int threads = (n_tokens == 1 && n_embd == 2048 && hc == 4) ? 256 : ((n_tokens <= 4) ? 512 : 1024);
    p2p_allreduce_hc_combine_bf16_kernel<<<1, threads, 0, (cudaStream_t)stream>>>(
        local_buf, res_hc, inject, local_flag, peer_flag, seq_counter,
        n_embd, hc, n_tokens);
}

// Fused Single-Phase BF16 BAR1 P2P AllReduce + HC Combine + Grouped RMSNorm (+ optional Q8_1) for T<=4, n_embd=2048, hc=4!
// Updates res_hc IN-PLACE and normalizes directly from registers -> eliminates 78+ kernel launches & 78+ res_hc DRAM round-trips!
__global__ void p2p_allreduce_hc_combine_rms_norm_2048_kernel(
    float* __restrict__ local_buf,
    float* __restrict__ res_hc,
    const float* __restrict__ inject,
    const float* __restrict__ gamma,
    float* __restrict__ xn,
    int8_t* __restrict__ xn_qs,
    float* __restrict__ xn_ds,
    uint32_t* __restrict__ local_ctrl,
    uint32_t* __restrict__ peer_ctrl,
    uint32_t* __restrict__ seq_counter,
    int n_tokens,
    float eps)
{
    constexpr int TILE = 524288;
    int tid = threadIdx.x; // 0..255 -> 8 contiguous floats per thread!
    int lane = tid & 31;
    int wid = tid >> 5;    // 0..7

    __shared__ uint32_t s_step;
    __shared__ float s_w[16];     // up to 4 tokens * 4 hc streams
    __shared__ float s_smem[4][8]; // per-stream reduction slots (zero cross-iteration race!)

    if (tid == 0) {
        uint32_t step = *seq_counter + 1u;
        *seq_counter = step;
        s_step = step;
    }
    if (tid < n_tokens * 4) {
        s_w[tid] = 2.0f * sigmoid_f(inject[tid]);
    }

    const float4* src4 = reinterpret_cast<const float4*>(local_buf);
    float4 a0_t0 = src4[tid * 2];
    float4 a1_t0 = src4[tid * 2 + 1];
    uint4 pack0 = pack_f4x2_to_bf16x8(a0_t0, a1_t0);
    __syncthreads();

    uint32_t step = s_step;
    int slot = (int)(step & 1u);
    uint4* peer_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(peer_ctrl + 64) + (size_t)slot * TILE);
    const uint4* recv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(local_ctrl + 64) + (size_t)slot * TILE);

    peer_u4[tid] = pack0;
    for (int tok = 1; tok < n_tokens; ++tok) {
        const float4* sp = src4 + (int64_t)tok * 512;
        peer_u4[tok * 256 + tid] = pack_f4x2_to_bf16x8(sp[tid * 2], sp[tid * 2 + 1]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_ctrl, step);
        while (ld_acquire_sys_u32(local_ctrl) < step) {}
    }
    __syncthreads();

    int d0 = tid * 2;
    int d1 = d0 + 1;
    int qblk = tid >> 2; // 0..63 (4 contiguous threads x 8 floats = exact 32-element Q8_1 block!)

    for (int tok = 0; tok < n_tokens; ++tok) {
        float4 a0, a1;
        if (tok == 0) {
            a0 = a0_t0;
            a1 = a1_t0;
        } else {
            const float4* sp = src4 + (int64_t)tok * 512;
            a0 = sp[d0];
            a1 = sp[d1];
        }
        float4 b0, b1;
        unpack_bf16x8_to_f4x2(ld_cg_u4(&recv_u4[tok * 256 + tid]), b0, b1);
        float4 s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
        float4 s1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float w = s_w[tok * 4 + c];
            int64_t ch_off = ((int64_t)tok * 4 + c) * 2048;
            float4* rp = reinterpret_cast<float4*>(res_hc + ch_off);
            float4 r_in0 = rp[d0];
            float4 r_in1 = rp[d1];
            float4 v0 = make_float4(fmaf(s0.x, w, r_in0.x), fmaf(s0.y, w, r_in0.y), fmaf(s0.z, w, r_in0.z), fmaf(s0.w, w, r_in0.w));
            float4 v1 = make_float4(fmaf(s1.x, w, r_in1.x), fmaf(s1.y, w, r_in1.y), fmaf(s1.z, w, r_in1.z), fmaf(s1.w, w, r_in1.w));
            rp[d0] = v0;
            rp[d1] = v1;

            float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                     + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            ss = warp_reduce_sum(ss);
            if (lane == 0) s_smem[c][wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? s_smem[c][lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) s_smem[c][0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            float inv = s_smem[c][0];

            const float4* gp = reinterpret_cast<const float4*>(gamma + (int64_t)c * 2048);
            float4 g0 = gp[d0];
            float4 g1 = gp[d1];
            float4 o0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
            float4 o1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
            float4* xout = reinterpret_cast<float4*>(xn + ch_off);
            xout[d0] = o0;
            xout[d1] = o1;

            if (xn_qs != nullptr) {
                float am = fmaxf(
                    fmaxf(fmaxf(fabsf(o0.x), fabsf(o0.y)), fmaxf(fabsf(o0.z), fabsf(o0.w))),
                    fmaxf(fmaxf(fabsf(o1.x), fabsf(o1.y)), fmaxf(fabsf(o1.z), fabsf(o1.w)))
                );
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                float d = am * (1.0f / 127.0f);
                float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
                char4* qout = reinterpret_cast<char4*>(xn_qs + ch_off);
                qout[d0] = make_char4(
                    (signed char)max(-127, min(127, __float2int_rn(o0.x * id))),
                    (signed char)max(-127, min(127, __float2int_rn(o0.y * id))),
                    (signed char)max(-127, min(127, __float2int_rn(o0.z * id))),
                    (signed char)max(-127, min(127, __float2int_rn(o0.w * id)))
                );
                qout[d1] = make_char4(
                    (signed char)max(-127, min(127, __float2int_rn(o1.x * id))),
                    (signed char)max(-127, min(127, __float2int_rn(o1.y * id))),
                    (signed char)max(-127, min(127, __float2int_rn(o1.z * id))),
                    (signed char)max(-127, min(127, __float2int_rn(o1.w * id)))
                );
                if ((tid & 3) == 0) {
                    xn_ds[((int64_t)tok * 4 + c) * 64 + qblk] = d;
                }
            }
        }
        if (tok + 1 < n_tokens) __syncthreads();
    }
}

extern "C" void q4_p2p_allreduce_hc_combine_rms_norm(
    float* local_buf,
    float* res_hc,
    const float* inject,
    const float* gamma,
    float* xn,
    int8_t* xn_qs,
    float* xn_ds,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int n_embd,
    int hc,
    int n_tokens,
    float eps,
    void* stream)
{
    if (n_tokens == 1 && n_embd == 2048 && hc == 4) {
        p2p_allreduce_hc_combine_rms_norm_2048_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
            local_buf, res_hc, inject, gamma, xn, xn_qs, xn_ds,
            local_flag, peer_flag, seq_counter, n_tokens, eps);
    } else if ((n_embd & 7) == 0) {
        int threads = (n_tokens <= 4) ? 512 : 1024;
        p2p_allreduce_bf16_inplace_kernel<<<1, threads, 0, (cudaStream_t)stream>>>(
            local_buf, local_flag, peer_flag, seq_counter, n_tokens * n_embd);
        q4_hc_combine_and_rms_norm(
            res_hc, local_buf, inject, gamma, xn, xn_qs, xn_ds,
            n_embd, hc, n_tokens, eps, stream);
    } else {
        q4_p2p_allreduce_hc_combine_f32(
            local_buf, res_hc, inject, local_flag, peer_flag, seq_counter,
            n_embd, hc, n_tokens, stream);
        q4_hc_grouped_rms_norm(
            res_hc, gamma, xn, xn_qs, xn_ds, n_embd, hc, n_tokens, eps, stream);
    }
}

// 2-GPU BAR1 P2P global argmax exchange + MTP chain step advance (zero host sync!)
// Uses the exact same 2-slot ping-pong layout (262144 u32s = 1 MiB per slot) and seq_counter!
__global__ void p2p_argmax_advance_kernel(
    const float* __restrict__ local_val,
    const int32_t* __restrict__ local_idx,
    int32_t* __restrict__ draft_out,
    int32_t* __restrict__ tok_ids_dev,
    int32_t* __restrict__ mtp_pos_dev,
    uint32_t* __restrict__ local_ctrl,
    uint32_t* __restrict__ peer_ctrl,
    uint32_t* __restrict__ seq_counter,
    int step_idx)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t step = *seq_counter + 1u;
    *seq_counter = step;
    int slot = (int)(step & 1u);

    uint32_t* peer_slot = peer_ctrl + 64 + (size_t)slot * 262144;
    const uint32_t* recv_slot = local_ctrl + 64 + (size_t)slot * 262144;

    float my_v = local_val[0];
    int32_t my_i = local_idx[0];
    peer_slot[0] = __float_as_uint(my_v);
    peer_slot[1] = (uint32_t)my_i;

    __threadfence_system();
    st_release_sys_u32(peer_ctrl, step);
    while (ld_acquire_sys_u32(local_ctrl) < step) {}

    uint32_t pv_u, pi_u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(pv_u) : "l"(recv_slot + 0) : "memory");
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(pi_u) : "l"(recv_slot + 1) : "memory");
    float peer_v = __uint_as_float(pv_u);
    int32_t peer_i = (int32_t)pi_u;

    int32_t win = (peer_v > my_v || (peer_v == my_v && peer_i < my_i)) ? peer_i : my_i;
    draft_out[step_idx] = win;
    tok_ids_dev[0] = win;
    mtp_pos_dev[0] += 1;
}

extern "C" void q4_p2p_argmax_advance(
    const float* local_val,
    const int32_t* local_idx,
    int32_t* draft_out,
    int32_t* tok_ids_dev,
    int32_t* mtp_pos_dev,
    uint32_t* local_flag,
    uint32_t* peer_flag,
    uint32_t* seq_counter,
    int step_idx,
    void* stream)
{
    p2p_argmax_advance_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
        local_val, local_idx, draft_out, tok_ids_dev, mtp_pos_dev,
        local_flag, peer_flag, seq_counter, step_idx);
}

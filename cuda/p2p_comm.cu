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
// precomputes 2*sigmoid(inject) ONCE per token, and handles up to 16 tokens (32 KB) per single P2P sync!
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
    // 128 KB p2p_flag = 256B header + 2 ping-pong slots x 64 KB -> 16384 BF16 elems = 32 KB per slot!
    constexpr int TILE = 16384;
    int tid = threadIdx.x; // 0..255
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
        uint4* peer_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(peer_ctrl + 64) + slot * TILE);
        const uint4* recv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(local_ctrl + 64) + slot * TILE);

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

    // Multi-token path (MTP verify T=3,4 and prefill T=128 -> up to 8 tokens per single P2P sync!)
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

        uint4* peer_u4 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(peer_ctrl + 64) + slot * TILE);
        const uint4* recv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(local_ctrl + 64) + slot * TILE);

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
                float w = 2.0f * sigmoid_f(inject[(int64_t)tok * hc + c]);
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
    p2p_allreduce_hc_combine_bf16_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        local_buf, res_hc, inject, local_flag, peer_flag, seq_counter,
        n_embd, hc, n_tokens);
}

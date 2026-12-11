#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string_view>
#include <vector>

namespace {
constexpr int block_k = 32;
constexpr int block_words = 8;
constexpr int warp_size = 32;
constexpr int tile_m = 16;
constexpr int tile_n = 8;
// ggml/src/ggml-common.h, Pascal fork e1cf842c7.
constexpr int codebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

struct WeightBlock {
    __half scale;
    uint8_t codes[block_k / 2];
};
static_assert(sizeof(WeightBlock) == 18);

__host__ __device__ uint32_t permute_bytes(uint32_t a, uint32_t b, uint32_t selectors) {
#ifdef __CUDA_ARCH__
    return __byte_perm(a, b, selectors);
#else
    const uint64_t bytes = (uint64_t(b) << 32) | a;
    uint32_t result = 0;
    for (int i = 0; i < 4; ++i) {
        const int byte = (selectors >> (4 * i)) & 7;
        result |= uint32_t((bytes >> (8 * byte)) & 255) << (8 * i);
    }
    return result;
#endif
}

// Adapt the Pascal fork's branch-free table lookup to four lane-local bytes.
// The caller first aligns each selected nibble to the low bits of its byte.
__host__ __device__ uint32_t expand_four(uint32_t packed_codes) {
    const uint32_t selectors = (packed_codes & 7u) | ((packed_codes >> 4) & 0x70u) |
                               ((packed_codes >> 8) & 0x700u) |
                               ((packed_codes >> 12) & 0x7000u);
    const uint32_t low = permute_bytes(0xbfad9881u, 0xf6eaddcfu, selectors);
    const uint32_t high = permute_bytes(0x26190d01u, 0x71594535u, selectors);
    const uint32_t flag = packed_codes & 0x08080808u;
    const uint32_t mask = (flag << 4) | ((flag << 4) - (flag >> 3));
    return low ^ ((low ^ high) & mask);
}

__device__ uint32_t load_codes(const WeightBlock& block, int word) {
    // IQ4_NL's 18-byte stride does not promise four-byte alignment.
    const uint8_t* bytes = block.codes + word * 4;
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}

// Proof kernel with one warp per output tile. Activations are already quantized
// and padded with zero bytes at K tails. Persistent weights are IQ4_NL blocks.
__global__ void iq4nl_w4a8(const uint32_t* activations, const float* activation_scales,
                          const WeightBlock* weights, float* output,
                          int m, int n, int groups) {
    const int lane = threadIdx.x;
    const int group = lane / 4;
    const int word = lane % 4;
    const int row = blockIdx.y * tile_m + group;
    const int col = blockIdx.x * tile_n + 2 * word;
    const int b_row = blockIdx.x * tile_n + group;
    float acc[4] = {};
    for (int g = 0; g < groups; ++g) {
        const int a_idx = (row * groups + g) * block_words + word;
        const int a_next = a_idx + 8 * groups * block_words;
        const uint32_t a0 = row < m ? activations[a_idx] : 0;
        const uint32_t a1 = row + 8 < m ? activations[a_next] : 0;
        const uint32_t a2 = row < m ? activations[a_idx + 4] : 0;
        const uint32_t a3 = row + 8 < m ? activations[a_next + 4] : 0;
        const uint32_t bits = b_row < n ? load_codes(weights[b_row * groups + g], word) : 0;
        const uint32_t b0 = expand_four(bits);
        const uint32_t b1 = expand_four(bits >> 4);
        int d0, d1, d2, d3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        const float q0 = row < m ? activation_scales[row * groups + g] : 0.0f;
        const float q1 = row + 8 < m ? activation_scales[(row + 8) * groups + g] : 0.0f;
        const float w0 = col < n ? __half2float(weights[col * groups + g].scale) : 0.0f;
        const float w1 = col + 1 < n ? __half2float(weights[(col + 1) * groups + g].scale) : 0.0f;
        acc[0] = fmaf(float(d0), q0 * w0, acc[0]);
        acc[1] = fmaf(float(d1), q0 * w1, acc[1]);
        acc[2] = fmaf(float(d2), q1 * w0, acc[2]);
        acc[3] = fmaf(float(d3), q1 * w1, acc[3]);
    }
    if (row < m && col < n) output[row * n + col] = acc[0];
    if (row < m && col + 1 < n) output[row * n + col + 1] = acc[1];
    if (row + 8 < m && col < n) output[(row + 8) * n + col] = acc[2];
    if (row + 8 < m && col + 1 < n) output[(row + 8) * n + col + 1] = acc[3];
}

int signed_byte(uint32_t x, int i) {
    const int val = (x >> (8 * i)) & 255;
    return val < 128 ? val : val - 256;
}

bool cpu_codebook_check() {
    for (uint32_t x = 0; x < 65536; ++x) {
        const uint32_t nibs = (x & 0xf) | ((x & 0xf0) << 4) |
                              ((x & 0xf00) << 8) | ((x & 0xf000) << 12);
        const uint32_t high_nibs = 0xf0f0f0f0u;
        const uint32_t output = expand_four(nibs | high_nibs);
        for (int i = 0; i < 4; ++i) {
            if (signed_byte(output, i) != codebook[(x >> (4 * i)) & 15]) return false;
        }
    }
    return true;
}

std::vector<float> reference(const std::vector<uint32_t>& act, const std::vector<float>& a_scale,
                             const std::vector<WeightBlock>& weights, int m, int n, int groups) {
    std::vector<float> out(m * n);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            float accum = 0.0f;
            for (int g = 0; g < groups; ++g) {
                int partial = 0;
                const auto& block = weights[c * groups + g];
                for (int k = 0; k < block_k; ++k) {
                    const int code = (block.codes[k % 16] >> (k < 16 ? 0 : 4)) & 15;
                    const int a = signed_byte(act[(r * groups + g) * block_words + k / 4], k % 4);
                    partial += a * codebook[code];
                }
                accum = std::fma(float(partial), a_scale[r * groups + g] * __half2float(block.scale), accum);
            }
            out[r * n + c] = accum;
        }
    }
    return out;
}

void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(1);
}

template<class T> T* copy_to_device(const std::vector<T>& src) {
    T* ptr;
    check(cudaMalloc(&ptr, src.size() * sizeof(T)));
    check(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

bool gpu_case(int m, int n, int k) {
    const int groups = (k + block_k - 1) / block_k;
    std::vector<uint32_t> act(m * groups * block_words);
    std::vector<float> scale(m * groups);
    std::vector<WeightBlock> weights(n * groups);
    for (int r = 0; r < m; ++r) {
        for (int g = 0; g < groups; ++g) {
            scale[r * groups + g] = float(1 + (r + g * 2) % 5) / 128.0f;
            for (int t = 0; t < block_k && g * block_k + t < k; ++t) {
                const unsigned a = (r * 37 + g * 71 + t * 83 + 9) & 255;
                act[(r * groups + g) * block_words + t / 4] |= uint32_t(a) << ((t % 4) * 8);
            }
        }
    }
    for (int c = 0; c < n; ++c) {
        for (int g = 0; g < groups; ++g) {
            auto& block = weights[c * groups + g];
            const int signed_scale = ((c + g) % 2 == 0 ? 1 : -1) * (1 + (c + g * 3) % 7);
            block.scale = __float2half(float(signed_scale) / 64.0f);
            for (int t = 0; t < block_k / 2; ++t) {
                const int low = (c * 7 + g * 13 + t * 3) & 15;
                const int high = (c * 5 + g * 3 + t * 7 + 1) & 15;
                block.codes[t] = uint8_t(low | (high << 4));
            }
        }
    }
    const auto expected = reference(act, scale, weights, m, n, groups);
    const auto da = copy_to_device(act);
    const auto ds = copy_to_device(scale);
    const auto dw = copy_to_device(weights);
    std::vector<float> out(m * n, NAN);
    auto dout = copy_to_device(out);
    const dim3 blocks((n + tile_n - 1) / tile_n, (m + tile_m - 1) / tile_m);
    iq4nl_w4a8<<<blocks, warp_size>>>(da, ds, dw, dout, m, n, groups);
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(dout));
    check(cudaFree(dw));
    check(cudaFree(ds));
    check(cudaFree(da));
    const bool pass = expected == out;
    std::printf("M=%d N=%d K=%d exact_float32=%s\n", m, n, k, pass ? "true" : "false");
    return pass;
}
} // namespace

int main(int argc, char** argv) {
    const std::string_view arg = argc == 2 ? argv[1] : "";
    if (arg != "--cpu-check" && arg != "--gpu-check") {
        std::fprintf(stderr, "Usage: %s --cpu-check | --gpu-check\n", argv[0]);
        return 2;
    }
    if (!cpu_codebook_check()) return 1;
    std::puts("IQ4_NL: verified all 65,536 four-code combinations");
    if (arg == "--cpu-check") return 0;

    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    if (props.major != 8 || props.minor != 6) {
        std::fprintf(stderr, "Expected SM 8.6, found SM %d.%d\n", props.major, props.minor);
        return 2;
    }
    return gpu_case(16, 8, 32) && gpu_case(19, 13, 77) && gpu_case(32, 24, 128) ? 0 : 1;
}

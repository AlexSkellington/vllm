#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {
constexpr int rows = 16;
constexpr int columns = 8;
constexpr int depth = 32;
constexpr int packed_depth = depth / 4;
constexpr int warp_width = 32;
constexpr int chains = 4;
constexpr int output_elements = rows * columns;
constexpr int macs_per_tile = output_elements * depth;

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

// Each lane owns four output cells in the same order in both implementations.
// B is packed by column so both paths read contiguous groups along K.
__device__ __forceinline__ void compute_imma(
    const uint32_t* a, const uint32_t* b, int row, int group_k, int rounds,
    int (&acc)[chains][4]
) {
    const uint32_t a0 = a[row * packed_depth + group_k];
    const uint32_t a1 = a[(row + 8) * packed_depth + group_k];
    const uint32_t a2 = a[row * packed_depth + group_k + 4];
    const uint32_t a3 = a[(row + 8) * packed_depth + group_k + 4];
    const uint32_t b0 = b[row * packed_depth + group_k];
    const uint32_t b1 = b[row * packed_depth + group_k + 4];
    for (int i = 0; i < rounds; ++i) {
#pragma unroll
        for (int c = 0; c < chains; ++c) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
}

__device__ __forceinline__ void dp4a(int& sum, uint32_t a, uint32_t b) {
    asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(sum) : "r"(a), "r"(b));
}

__device__ __forceinline__ void compute_dp4a(
    const uint32_t* a, const uint32_t* b, int row, int col, int rounds,
    int (&acc)[chains][4]
) {
    uint32_t a0[packed_depth], a1[packed_depth];
    uint32_t b0[packed_depth], b1[packed_depth];
#pragma unroll
    for (int k = 0; k < packed_depth; ++k) {
        a0[k] = a[row * packed_depth + k];
        a1[k] = a[(row + 8) * packed_depth + k];
        b0[k] = b[col * packed_depth + k];
        b1[k] = b[(col + 1) * packed_depth + k];
    }
    for (int i = 0; i < rounds; ++i) {
#pragma unroll
        for (int k = 0; k < packed_depth; ++k) {
#pragma unroll
            for (int c = 0; c < chains; ++c) {
                dp4a(acc[c][0], a0[k], b0[k]);
                dp4a(acc[c][1], a0[k], b1[k]);
                dp4a(acc[c][2], a1[k], b0[k]);
                dp4a(acc[c][3], a1[k], b1[k]);
            }
        }
    }
}

enum class Mode { imma, dp4a, hybrid };

template<Mode mode>
__global__ void overlap_tiles(
    const uint32_t* a, const uint32_t* b, int* out, int rounds, int dp_warps
) {
    const int lane = threadIdx.x % warp_width;
    const int row = lane / 4;
    const int col = (lane % 4) * 2;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / warp_width;
    int acc[chains][4];
#pragma unroll
    for (int c = 0; c < chains; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[c][j] = c * 17 + lane - 23;
        }
    }
    bool use_dp4a = mode == Mode::dp4a;
    if constexpr (mode == Mode::hybrid) {
        const int warps = gridDim.x * (blockDim.x / warp_width);
        // Spread exactly dp_warps among the workers. Each warp chooses one arm.
        use_dp4a = int64_t(warp + 1) * dp_warps / warps != int64_t(warp) * dp_warps / warps;
    }
    if (use_dp4a) {
        compute_dp4a(a, b, row, col, rounds, acc);
    } else {
        compute_imma(a, b, row, lane % 4, rounds, acc);
    }
#pragma unroll
    for (int c = 0; c < chains; ++c) {
        int* tile = out + (warp * chains + c) * output_elements;
        tile[row * columns + col] = acc[c][0];
        tile[row * columns + col + 1] = acc[c][1];
        tile[(row + 8) * columns + col] = acc[c][2];
        tile[(row + 8) * columns + col + 1] = acc[c][3];
    }
}

int signed_byte(uint32_t word, int byte) {
    const int value = (word >> (8 * byte)) & 255;
    return value < 128 ? value : value - 256;
}

std::vector<uint32_t> sample_operands(int n, std::mt19937& rng) {
    std::vector<uint32_t> data(n);
    for (auto& word : data) {
        word = rng();
    }
    return data;
}

std::vector<int> reference(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    std::vector<int> tile(output_elements);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
            for (int k = 0; k < depth; ++k) {
                const int x = signed_byte(a[row * packed_depth + k / 4], k % 4);
                const int y = signed_byte(b[col * packed_depth + k / 4], k % 4);
                tile[row * columns + col] += x * y;
            }
        }
    }
    return tile;
}

bool verify(const std::vector<int>& output, const std::vector<int>& tile, int warps, int rounds) {
    for (int warp = 0; warp < warps; ++warp) {
        for (int chain = 0; chain < chains; ++chain) {
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < columns; ++col) {
                    const int element = row * columns + col;
                    const int lane = (row % 8) * 4 + col / 2;
                    const int expected = chain * 17 + lane - 23 + tile[element] * rounds;
                    const int actual = output[(warp * chains + chain) * output_elements + element];
                    if (actual != expected) {
                        std::fprintf(stderr,
                            "Incorrect output at warp=%d chain=%d row=%d col=%d: %d != %d\n",
                            warp, chain, row, col, actual, expected);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

void launch(int dp_warps, int warps, int blocks, int threads, int rounds,
            const uint32_t* a, const uint32_t* b, int* output) {
    if (dp_warps == warps) {
        overlap_tiles<Mode::dp4a><<<blocks, threads>>>(a, b, output, rounds, dp_warps);
    } else if (dp_warps == 0) {
        overlap_tiles<Mode::imma><<<blocks, threads>>>(a, b, output, rounds, dp_warps);
    } else {
        overlap_tiles<Mode::hybrid><<<blocks, threads>>>(a, b, output, rounds, dp_warps);
    }
    check(cudaGetLastError());
}

int parse(std::string_view s, int low, int high) {
    int n = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
    if (result.ec != std::errc() || result.ptr != s.data() + s.size() || n < low || n > high) {
        std::fprintf(stderr, "Expected an integer in [%d, %d], got %.*s\n",
                     low, high, static_cast<int>(s.size()), s.data());
        std::exit(2);
    }
    return n;
}

struct Trial {
    int dp_warps;
    std::vector<float> times;
};
} // namespace

int main(int argc, char** argv) {
    const std::string_view action = argc > 1 ? argv[1] : "";
    if ((action != "--run" && action != "--smoke") || argc > 8 ||
        (action == "--smoke" && argc > 3)) {
        std::fprintf(stderr,
            "Usage: %s --smoke [gpu]\n"
            "       %s --run [gpu] [warps_per_cta] [ctas_per_sm] [rounds] "
            "[samples] [dp4a_work_percent]\n", argv[0], argv[0]);
        return action == "--help" ? 0 : 2;
    }
    const bool smoke = action == "--smoke";
    const int gpu = argc > 2 ? parse(argv[2], 0, 128) : 0;
    const int warps_per_cta = argc > 3 ? parse(argv[3], 1, 16) : 8;
    const int ctas_per_sm = argc > 4 ? parse(argv[4], 1, 16) : 4;
    const int rounds = argc > 5 ? parse(argv[5], 1, 1024) : (smoke ? 3 : 128);
    const int samples = argc > 6 ? parse(argv[6], 1, 99) : (smoke ? 1 : 9);
    const std::vector<int> percentages = argc > 7 ? std::vector<int>{parse(argv[7], 0, 100)}
                                                  : std::vector<int>{0, 5, 10, 20, 30, 50, 100};
    const int warmups = smoke ? 0 : 2;

    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, gpu));
    if (props.major != 8 || props.minor != 6) {
        std::fprintf(stderr, "This benchmark requires SM 8.6. Found SM %d.%d.\n", props.major, props.minor);
        return 2;
    }
    check(cudaSetDevice(gpu));
    const int blocks = smoke ? 4 : props.multiProcessorCount * ctas_per_sm;
    const int warps = blocks * warps_per_cta;
    const int threads = warps_per_cta * warp_width;
    const size_t elements = static_cast<size_t>(warps) * chains * output_elements;
    std::vector<Trial> trials;
    for (int percent : percentages) {
        trials.push_back({(warps * percent + 50) / 100, {}});
    }
    std::mt19937 rng(0x86);
    const auto a = sample_operands(rows * packed_depth, rng);
    const auto b = sample_operands(columns * packed_depth, rng);
    const auto expected = reference(a, b);
    std::vector<int> output(elements);
    uint32_t *da, *db;
    int* dout;
    check(cudaMalloc(&da, a.size() * sizeof(uint32_t)));
    check(cudaMalloc(&db, b.size() * sizeof(uint32_t)));
    check(cudaMalloc(&dout, elements * sizeof(int)));
    check(cudaMemcpy(da, a.data(), a.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), b.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    std::fprintf(stderr, "%s, SMs=%d, blocks=%d, threads=%d, rounds=%d, chains=%d\n",
                 props.name, props.multiProcessorCount, blocks, threads, rounds, chains);
    const int modes = static_cast<int>(trials.size());
    for (int trial = 0; trial < warmups + samples; ++trial) {
        for (int offset = 0; offset < modes; ++offset) {
            Trial& result = trials[(trial + offset) % modes];
            // A sentinel prevents a missing store from passing verification on
            // the previous mode's identical output.
            check(cudaMemset(dout, 0x7f, elements * sizeof(int)));
            check(cudaEventRecord(start));
            launch(result.dp_warps, warps, blocks, threads, rounds, da, db, dout);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float elapsed_ms;
            check(cudaEventElapsedTime(&elapsed_ms, start, stop));
            if (trial >= warmups) {
                result.times.push_back(elapsed_ms);
            }
            if (trial == 0) {
                check(cudaMemcpy(output.data(), dout, elements * sizeof(int), cudaMemcpyDeviceToHost));
                if (!verify(output, expected, warps, rounds)) {
                    return 1;
                }
            }
        }
    }
    const int64_t tile_count = int64_t(warps) * rounds * chains;
    const int64_t macs = tile_count * macs_per_tile;
    std::puts("imma_tiles,dp4a_tiles,dp4a_math_pct,samples,ms_median,ms_min,ms_max,tmac_per_s");
    for (auto& result : trials) {
        auto& t = result.times;
        std::sort(t.begin(), t.end());
        const float median = (t[(t.size() - 1) / 2] + t[t.size() / 2]) * 0.5f;
        const int64_t dp_tiles = int64_t(result.dp_warps) * rounds * chains;
        std::printf("%lld,%lld,%.4f,%zu,%.7g,%.7g,%.7g,%.7g\n",
                    static_cast<long long>(tile_count - dp_tiles), static_cast<long long>(dp_tiles),
                    100.0 * result.dp_warps / warps, t.size(), median, t.front(), t.back(), macs / (median * 1e9));
    }
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    check(cudaFree(dout));
    check(cudaFree(db));
    check(cudaFree(da));
    return 0;
}

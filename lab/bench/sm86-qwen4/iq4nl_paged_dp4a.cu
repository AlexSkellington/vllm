// Standalone SM86 correctness prototype. Packed layout matches GGML IQ4_NL.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kGroup = 32;
constexpr int kBlockBytes = 18;
constexpr int kThreads = 128;
constexpr int kMaxHead = 256;
constexpr int kRows = 32;

__device__ __constant__ int8_t kCodebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ float block_scale(const uint8_t* block) {
    const uint16_t bits = static_cast<uint16_t>(block[0]) |
                          (static_cast<uint16_t>(block[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ int code_at(const uint8_t* block, int index) {
    const uint8_t byte = block[2 + (index & 15)];
    return kCodebook[index < 16 ? byte & 15 : byte >> 4];
}

__device__ uint32_t pack_byte(int value, int index) {
    return static_cast<uint32_t>(static_cast<uint8_t>(value)) << (8 * index);
}

__device__ float key_dot(
    const uint8_t* key, const uint32_t* q_bytes, const float* q_scales, int groups) {
    float score = 0.0f;
    for (int group = 0; group < groups; ++group) {
        const uint8_t* block = key + group * kBlockBytes;
        int partial = 0;
        for (int word = 0; word < kGroup / 4; ++word) {
            uint32_t levels = 0;
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                levels |= pack_byte(code_at(block, word * 4 + lane), lane);
            }
            partial = __dp4a(static_cast<int>(q_bytes[group * (kGroup / 4) + word]),
                             static_cast<int>(levels), partial);
        }
        score = fmaf(static_cast<float>(partial), q_scales[group] * block_scale(block), score);
    }
    return score;
}

__device__ float value_at(const uint8_t* row, int index) {
    const uint8_t* block = row + (index / kGroup) * kBlockBytes;
    return block_scale(block) * code_at(block, index % kGroup);
}

__global__ void iq4nl_paged_dp4a(
    const float* queries,
    const uint8_t* key,
    const uint8_t* value,
    const int32_t* page_tables,
    const int32_t* positions,
    const int32_t* selected,
    float* output,
    float* lse,
    int q_heads,
    int kv_heads,
    int head_dim,
    int physical_pages,
    int page_size,
    int table_width,
    int selected_width,
    float scale) {
    const int query = blockIdx.x;
    const int q_head = blockIdx.y;
    const int kv_head = q_head / (q_heads / kv_heads);
    const int thread = threadIdx.x;
    const int groups = head_dim / kGroup;
    const int row_bytes = groups * kBlockBytes;
    const size_t q_row = static_cast<size_t>(query) * q_heads + q_head;
    const float* q_ptr = queries + q_row * head_dim;
    const int position = positions[query];
    const int count = selected ? selected_width : position + 1;

    __shared__ uint32_t q_bytes[kMaxHead / 4];
    __shared__ float q_scales[kMaxHead / kGroup];
    __shared__ size_t row_offsets[kRows];
    __shared__ float weights[kRows];
    __shared__ float maximum, total_weight, tile_rescale;
    if (thread < groups) {
        const float* block = q_ptr + thread * kGroup;
        float amax = 0.0f;
        for (int j = 0; j < kGroup; ++j) {
            amax = fmaxf(amax, fabsf(block[j]));
        }
        q_scales[thread] = amax / 127.0f;
        const float inverse = amax == 0.0f ? 0.0f : 127.0f / amax;
        for (int word = 0; word < kGroup / 4; ++word) {
            uint32_t packed = 0;
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const int code = max(-127, min(127, __float2int_rn(block[word * 4 + lane] * inverse)));
                packed |= pack_byte(code, lane);
            }
            q_bytes[thread * (kGroup / 4) + word] = packed;
        }
    }
    if (thread == 0) {
        maximum = -CUDART_INF_F;
        total_weight = 0.0f;
    }
    __syncthreads();

    float low = 0.0f;
    float high = 0.0f;
    const size_t invalid = static_cast<size_t>(-1);
    for (int start = 0; start < count; start += kRows) {
        if (thread < kRows) {
            const int item = start + thread;
            int logical = -1;
            if (item < count) {
                logical = selected ? selected[static_cast<size_t>(query) * selected_width + item]
                                   : item;
            }
            size_t offset = invalid;
            if (logical >= 0 && logical <= position && logical / page_size < table_width) {
                const int physical = page_tables[static_cast<size_t>(query) * table_width +
                                                 logical / page_size];
                if (physical >= 0 && physical < physical_pages) {
                    const size_t token = static_cast<size_t>(physical) * page_size +
                                         logical % page_size;
                    offset = (token * kv_heads + kv_head) * row_bytes;
                }
            }
            row_offsets[thread] = offset;
            weights[thread] = offset == invalid ? -CUDART_INF_F :
                scale * key_dot(key + offset, q_bytes, q_scales, groups);
        }
        __syncthreads();

        if (thread == 0) {
            float next_max = maximum;
            for (int row = 0; row < kRows; ++row) {
                next_max = fmaxf(next_max, weights[row]);
            }
            tile_rescale = total_weight == 0.0f ? 0.0f : expf(maximum - next_max);
            total_weight *= tile_rescale;
            for (int row = 0; row < kRows; ++row) {
                weights[row] = row_offsets[row] == invalid ? 0.0f : expf(weights[row] - next_max);
                total_weight += weights[row];
            }
            maximum = next_max;
        }
        __syncthreads();

        low *= tile_rescale;
        high *= tile_rescale;
        for (int row = 0; row < kRows; ++row) {
            if (weights[row] == 0.0f) {
                continue;
            }
            const uint8_t* values = value + row_offsets[row];
            if (thread < head_dim) {
                low = fmaf(weights[row], value_at(values, thread), low);
            }
            if (thread + kThreads < head_dim) {
                high = fmaf(weights[row], value_at(values, thread + kThreads), high);
            }
        }
        __syncthreads();
    }
    const float reciprocal = total_weight != 0.0f ? 1.0f / total_weight : 0.0f;
    if (thread < head_dim) {
        output[q_row * head_dim + thread] = low * reciprocal;
    }
    if (thread + kThreads < head_dim) {
        output[q_row * head_dim + thread + kThreads] = high * reciprocal;
    }
    if (thread == 0 && lse != nullptr) {
        lse[q_row] = total_weight != 0.0f ? maximum + logf(total_weight) : -CUDART_INF_F;
    }
}

}  // namespace

// Device buffers. page_tables is [num_queries, table_width]. Optional selected
// rows are logical indices [num_queries, selected_width] with -1 padding.
// Callers validate finite inputs, unique selected rows and sequence metadata.
extern "C" int launch_iq4nl_paged_dp4a(
    const float* queries,
    const uint8_t* key,
    const uint8_t* value,
    const int32_t* page_tables,
    const int32_t* positions,
    const int32_t* selected,
    float* output,
    float* lse,
    int num_queries,
    int q_heads,
    int kv_heads,
    int head_dim,
    int physical_pages,
    int page_size,
    int table_width,
    int selected_width,
    float scale,
    cudaStream_t stream) {
    if (!queries || !key || !value || !page_tables || !positions || !output ||
        num_queries <= 0 || q_heads <= 0 || q_heads > 65535 || kv_heads <= 0 ||
        q_heads % kv_heads != 0 || head_dim <= 0 || head_dim > kMaxHead ||
        head_dim % kGroup != 0 || physical_pages <= 0 || page_size <= 0 ||
        table_width <= 0 || (selected && selected_width <= 0) ||
        !isfinite(scale) || scale <= 0.0f) {
        return cudaErrorInvalidValue;
    }
    iq4nl_paged_dp4a<<<dim3(num_queries, q_heads), kThreads, 0, stream>>>(
        queries, key, value, page_tables, positions, selected, output, lse,
        q_heads, kv_heads, head_dim, physical_pages, page_size, table_width,
        selected_width, scale);
    return cudaGetLastError();
}

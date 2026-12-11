// SPDX-License-Identifier: Apache-2.0
// CPU implementation of the lab's weighted, signed RTN scale search.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

static constexpr int kGroup = 128;

static float bf16_to_float(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static float sum_lanes(__m256 value) {
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    halves = _mm_hadd_ps(halves, halves);
    return _mm_cvtss_f32(_mm_hadd_ps(halves, halves));
}

static __m256 code(__m256 input, __m256 inv, __m256 lower, __m256 upper) {
    const auto rounded = _mm256_round_ps(_mm256_mul_ps(input, inv),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_min_ps(_mm256_max_ps(rounded, lower), upper);
}

extern "C" int alexct_lsq_group128(
    const uint16_t *source, const float *importance, int rows, int columns,
    int bits, int8_t *codes, uint16_t *scales, int threads
) {
    if (!source || !codes || !scales || rows < 1 || columns < kGroup ||
        columns % kGroup != 0 || (bits != 4 && bits != 5) || threads < 1) {
        return 1;
    }
    const int groups_per_row = columns / kGroup;
    const int64_t groups = int64_t(rows) * groups_per_row;
    const int negative = -(1 << (bits - 1));
    const int positive = -negative - 1;
    const auto lower = _mm256_set1_ps(float(negative));
    const auto upper = _mm256_set1_ps(float(positive));
    float max_error = 0;
    float max_abs = 0;
    int invalid = 0;

    #pragma omp parallel for num_threads(threads) schedule(static) reduction(max:max_error,max_abs) reduction(|:invalid)
    for (int64_t group = 0; group < groups; ++group) {
        const uint16_t *weights = source + group * kGroup;
        const float *column_importance = importance
            ? importance + (group % groups_per_row) * kGroup : nullptr;
        alignas(32) float x[kGroup];
        float largest = 0;
        for (int lane = 0; lane < kGroup; ++lane) {
            x[lane] = bf16_to_float(weights[lane]);
            if (!std::isfinite(x[lane])) invalid = 1;
            if (std::abs(x[lane]) > std::abs(largest)) largest = x[lane];
        }
        max_abs = std::max(max_abs, std::abs(largest));
        if (largest == 0) {
            std::memset(codes + group * kGroup, 0, kGroup);
            scales[group] = 0;
            continue;
        }

        __m256 xs[kGroup / 8];
        __m256 wx[kGroup / 8];
        __m256 w[kGroup / 8];
        auto squares = _mm256_setzero_ps();
        for (int block = 0; block < kGroup / 8; ++block) {
            xs[block] = _mm256_load_ps(x + block * 8);
            squares = _mm256_add_ps(squares, _mm256_mul_ps(xs[block], xs[block]));
        }
        const auto variance = _mm256_set1_ps(sum_lanes(squares) * (2.0f / kGroup));
        for (int block = 0; block < kGroup / 8; ++block) {
            auto value = xs[block];
            auto spread = _mm256_sqrt_ps(_mm256_add_ps(variance, _mm256_mul_ps(value, value)));
            w[block] = column_importance
                ? _mm256_mul_ps(_mm256_loadu_ps(column_importance + block * 8), spread)
                : spread;
            wx[block] = _mm256_mul_ps(w[block], value);
        }

        float best_score = -1;
        float best_scale = 0;
        for (const int target : {negative, positive}) {
            for (int step = -9; step <= 9; ++step) {
                const auto inverse = _mm256_set1_ps(
                    (float(target) + (target < 0 ? 0.1f * step : -0.1f * step)) / largest);
                auto sum_lx = _mm256_setzero_ps();
                auto sum_l2 = _mm256_setzero_ps();
                for (int block = 0; block < kGroup / 8; ++block) {
                    const auto q = code(xs[block], inverse, lower, upper);
                    sum_lx = _mm256_add_ps(sum_lx, _mm256_mul_ps(wx[block], q));
                    sum_l2 = _mm256_add_ps(sum_l2, _mm256_mul_ps(_mm256_mul_ps(w[block], q), q));
                }
                const float lx = sum_lanes(sum_lx);
                const float l2 = sum_lanes(sum_l2);
                const float score = l2 > 0 ? lx * lx / std::max(l2, 1e-30f) : 0;
                if (score > best_score) {
                    best_score = score;
                    best_scale = lx / std::max(l2, 1e-30f);
                }
            }
        }

        const auto stored = float_to_bf16(best_scale);
        const float scale = bf16_to_float(stored);
        scales[group] = stored;
        if (scale == 0) {
            std::memset(codes + group * kGroup, 0, kGroup);
            max_error = std::max(max_error, std::abs(largest));
            continue;
        }
        const auto divisor = _mm256_set1_ps(scale);
        const auto one = _mm256_set1_ps(1.0f);
        for (int block = 0; block < kGroup / 8; ++block) {
            const auto rounded = code(_mm256_div_ps(xs[block], divisor), one, lower, upper);
            alignas(32) int32_t packed[8];
            _mm256_store_si256(reinterpret_cast<__m256i *>(packed), _mm256_cvttps_epi32(rounded));
            for (int lane = 0; lane < 8; ++lane) {
                const int offset = block * 8 + lane;
                codes[group * kGroup + offset] = int8_t(packed[lane]);
                max_error = std::max(max_error, std::abs(x[offset] - packed[lane] * scale));
            }
        }
    }
    return invalid || max_error / std::max(max_abs, 1e-30f) >= 0.5f ? 2 : 0;
}

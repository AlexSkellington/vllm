#pragma once

#include <humming/datatype/base_conversion.cuh>
#include <humming/datatype/dtypes.cuh>
#include <humming/utils/all.cuh>


template <class SourceType, class TargetType, bool kHasZeroPoint>
CUDA_INLINE uint32_t uint_to_int(uint32_t val, const uint32_t &zp_val) {
  static_assert(SourceType::kBits < TargetType::kBits);
  static_assert(SourceType::kIsIntegerType);
  static_assert(!SourceType::kIsSigned);
  static_assert(std::is_same<TargetType, Int8>::value || std::is_same<TargetType, Int4>::value);

  constexpr uint32_t one = std::is_same<TargetType, Int8>::value ? 0x01010101 : 0x11111111;
  constexpr uint32_t mask1 = (one << SourceType::kBits) - one;
  constexpr uint32_t mask2 = std::is_same<TargetType, Int8>::value ? 0x80808080 : 0x88888888;
  constexpr uint32_t fixed_zp_val = one << (SourceType::kBits - 1);

  uint32_t final_zp_val = kHasZeroPoint ? zp_val : fixed_zp_val;
  return (lop3_and_or(val, mask1, mask2) - final_zp_val) ^ mask2;
}


template <class SourceType, class TargetType, bool kHasZeroPoint, bool kIsFpZeroPoint>
CUDA_INLINE uint32_t uint_to_f16(uint32_t val, const uint32_t &zp_val) {
  using scalar_t2 = typename F16Conversion<TargetType>::scalar_t2;
  static_assert(SourceType::kIsIntegerType);
  static_assert(!SourceType::kIsSigned);
  static_assert(TargetType::kIsFloatingPointType);
  static_assert(TargetType::kBits == 16);
  static_assert(SourceType::kBits <= TargetType::kMantissaBits);

  constexpr uint32_t base = std::is_same<TargetType, Float16>::value ? 0x64006400 : 0x43004300;
  constexpr uint32_t fixed_zp_val = (0x00010001 << (SourceType::kBits - 1)) + base;
  constexpr uint32_t mask = ((0x00010001 << SourceType::kBits) - 0x00010001);

  uint32_t extracted_val = lop3_and_or(val, mask, base);
  scalar_t2 extracted_val_half2 = *reinterpret_cast<scalar_t2 *>(&extracted_val);

  uint32_t final_zp_val = kHasZeroPoint ? zp_val : fixed_zp_val;
  if constexpr (kIsFpZeroPoint) final_zp_val = base;
  const scalar_t2 zp_half2 = *reinterpret_cast<const scalar_t2 *>(&final_zp_val);
  extracted_val_half2 = __hsub2(extracted_val_half2, zp_half2);

  return *reinterpret_cast<uint32_t *>(&extracted_val_half2);
};


template <class SourceType, class TargetType, bool kHasZeroPoint, bool kIsFpZeroPoint>
CUDA_INLINE uint32_t normalized_uint_to_fp(uint32_t val, const uint32_t &zp_val) {
  static_assert(SourceType::kIsIntegerType);
  static_assert(!SourceType::kIsSigned);
  static_assert(TargetType::kIsFloatingPointType);
  static_assert(TargetType::kIsSigned);
  static_assert(SourceType::kBits <= TargetType::kMantissaBits + 2);
  static_assert(SourceType::kBits < TargetType::kBits);
  static_assert(TargetType::kBits == 16 || TargetType::kBits == 8 || TargetType::kBits == 4);

  constexpr uint32_t one = TargetType::kBits == 16 ? 0x00010001 : (TargetType::kBits == 8 ? 0x01010101 : 0x11111111);

  if constexpr (!kHasZeroPoint) {
    constexpr uint32_t mask1 = one << (SourceType::kBits - 1);
    constexpr uint32_t mask2 = mask1 - one;
    constexpr uint32_t delta_bits1 = TargetType::kBits - SourceType::kBits;
    constexpr uint32_t delta_bits2 = SourceType::kBits - 1;

    uint32_t sign_bit = val & mask1;
    return lop3_and_or(val, mask2, sign_bit << delta_bits1) + (sign_bit >> delta_bits2);
  } else {
    constexpr uint32_t mask1 = (one << SourceType::kBits) - one;
    constexpr uint32_t mask2 = ((one << (TargetType::kBits - 1)) - one) ^ mask1;
    constexpr uint32_t sign_mask = one << (TargetType::kBits - 1);

    uint32_t zp_val1 = kIsFpZeroPoint ? 0 : zp_val;
    uint32_t zp_val2 = zp_val1 + 1;
    uint32_t val2 = lop3_and_or(val, mask1, mask2);
    uint32_t sign_bit = (val2 + (zp_val1 * one)) & sign_mask;
    uint32_t val3 = (sign_bit >> (TargetType::kBits - 1)) * zp_val2 + val2;
    return lop3_and_or(val3, mask1, sign_bit);
  }
};


template <class SourceType, class TargetType>
CUDA_INLINE uint32_t fp_to_fp(uint32_t val) {
  static_assert(SourceType::kIsFloatingPointType);
  static_assert(TargetType::kIsFloatingPointType);
  static_assert(SourceType::kBits < TargetType::kBits);
  static_assert(!SourceType::kIsSigned || TargetType::kIsSigned);
  static_assert(TargetType::kBits == 16 || TargetType::kBits == 8 || TargetType::kBits == 4);
  static_assert(SourceType::kExponentBits <= TargetType::kExponentBits);
  static_assert(SourceType::kMantissaBits <= TargetType::kMantissaBits + (SourceType::kExponentBits == 0));
  static_assert(SourceType::kIsSigned || std::is_same<SourceType, Float8E8M0>::value || std::is_same<SourceType, Float8E5M3>::value);

  constexpr uint32_t repeated_one = 0xFFFFFFFFu / ((1ull << TargetType::kBits) - 1);
  constexpr uint32_t target_signbit_mask = repeated_one << (TargetType::kBits - 1);
  constexpr uint32_t signbit_mask = SourceType::kIsSigned ? target_signbit_mask : 0;
  constexpr uint32_t nonsign_bits = SourceType::kExponentBits + SourceType::kMantissaBits;
  constexpr uint32_t shifted_mask = (repeated_one << nonsign_bits) - repeated_one;
  constexpr uint32_t mask = shifted_mask << (TargetType::kBits - SourceType::kBits);

  if constexpr (SourceType::kExponentBits == 0) {
    constexpr uint32_t shift = TargetType::kBits - SourceType::kBits;
    uint32_t magnitude = (val & mask) >> shift;
    if constexpr (TargetType::kBits == 16) {
      using MagnitudeType = IntegerType<false, SourceType::kMantissaBits>;
      magnitude = uint_to_f16<MagnitudeType, TargetType, false, true>(magnitude, 0);
    }
    return lop3_and_or(val, signbit_mask, magnitude);
  } else {
    constexpr uint32_t diff_exp_bits = TargetType::kExponentBits - SourceType::kExponentBits + TargetType::kIsSigned - SourceType::kIsSigned;
    if constexpr (!SourceType::kIsSigned) {
      return (val & mask) >> diff_exp_bits;
    } else {
      return lop3_and_or(val, signbit_mask, (val & mask) >> diff_exp_bits);
    }
  }
};


template <>
CUDA_INLINE uint32_t fp_to_fp<Float8E8M0, Float16>(uint32_t val) {
  // FP16 scales are prepacked as E5M0: high five bits are the biased exponent.
  // The low three bits are padding and must not affect the result.
  return (val >> 1) & 0x7C007C00u;
}




// lab (AS1 2026-11-22): Iq4nl7Type -> 16-bit float pair. `val` holds the two indices in bits [3:0] and [19:16] (the
// UInt4 lanes uint_to_f16 reads). Table bytes = KV_NL7 + 64.
template <class TargetType>
CUDA_INLINE uint32_t lut7_to_f16(uint32_t val) {
  using scalar_t2 = typename F16Conversion<TargetType>::scalar_t2;
  constexpr uint32_t kT0 = 0x20160C00u;  // 0, 12, 22, 32
  constexpr uint32_t kT1 = 0x3B352E28u;  // 40, 46, 53, 59
  constexpr uint32_t kT2 = 0x534C4640u;  // 64, 70, 76, 83
  constexpr uint32_t kT3 = 0x786C625Au;  // 90, 98, 108, 120
  constexpr uint32_t base = std::is_same<TargetType, Float16>::value ? 0x64006400u : 0x43004300u;
  constexpr uint32_t offset = base + 0x00400040u;
  const uint32_t s = (val & 0xFu) | ((val >> 8) & 0xF00u);       // selector nibbles 0 and 2 -> output bytes 0 and 2
  const uint32_t s7 = s & 0x0707u;
  const uint32_t lo = __byte_perm(kT0, kT1, s7);
  const uint32_t hi = __byte_perm(kT2, kT3, s7);
  const uint32_t t = __byte_perm(lo, hi, 0x3210u | ((s & 0x0808u) >> 1));
  uint32_t r = (t & 0x00FF00FFu) | base;
  uint32_t o = offset;
  scalar_t2 v = __hsub2(*reinterpret_cast<scalar_t2 *>(&r), *reinterpret_cast<scalar_t2 *>(&o));
  return *reinterpret_cast<uint32_t *>(&v);
}

template <class TargetType>
CUDA_INLINE uint32_t iq4nl_to_f16(uint32_t val) {
  using scalar_t2 = typename F16Conversion<TargetType>::scalar_t2;
  constexpr uint32_t base =
      std::is_same<TargetType, Float16>::value ? 0x64006400u : 0x43004300u;
  const uint32_t selectors = (val & 0xFu) | ((val >> 8) & 0xF00u);
  const uint32_t low_selectors = selectors & 0x0707u;
  const uint32_t negative = __byte_perm(0x4153687Fu, 0x0A162331u, low_selectors);
  const uint32_t positive = __byte_perm(0x26190D01u, 0x71594535u, low_selectors);
  const uint32_t magnitudes =
      __byte_perm(negative, positive, 0x3210u | ((selectors & 0x0808u) >> 1));
  uint32_t biased = base | (magnitudes & 0x007F007Fu);
  uint32_t offset = base;
  const scalar_t2 magnitude =
      __hsub2(*reinterpret_cast<scalar_t2 *>(&biased), *reinterpret_cast<scalar_t2 *>(&offset));
  const uint32_t negative_selectors = ~selectors & 0x0808u;
  const uint32_t sign = ((negative_selectors & 0x8u) << 12)
                        | ((negative_selectors & 0x800u) << 20);
  return *reinterpret_cast<const uint32_t *>(&magnitude) | sign;
}

template <class SourceType, class TargetType, bool kHasZeroPoint, bool kIsFpZeroPoint>
CUDA_INLINE uint32_t dequant_single(uint32_t val, const uint32_t &zp_val) {
  if constexpr (SourceType::kIsSignBinary) {  // Alex_C.T W1: bit b -> 2b - 1
    static_assert(SourceType::kBits == 1 && !kHasZeroPoint);
    if constexpr (std::is_same<TargetType, Int8>::value) {
      // per byte: (b << 1 | 0x80) - 1 = 0x7F or 0x81, ^ 0x80 -> 0xFF (-1) or 0x01 (+1); no borrow crosses bytes
      const uint32_t x = (val & 0x01010101u) << 1;
      return ((x | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
    } else {
      static_assert(TargetType::kIsFloatingPointType && TargetType::kBits == 16);
      using scalar_t2 = typename F16Conversion<TargetType>::scalar_t2;
      uint32_t b = uint_to_f16<UInt1, TargetType, false, true>(val, 0);   // exact 0.0 / 1.0 pair
      uint32_t two = 0x40004000u;                                          // 2.0 pair (same bits in f16 and bf16)
      uint32_t minus_one = std::is_same<TargetType, Float16>::value ? 0xBC00BC00u : 0xBF80BF80u;
      scalar_t2 r = __hfma2(*reinterpret_cast<scalar_t2 *>(&b), *reinterpret_cast<scalar_t2 *>(&two),
                            *reinterpret_cast<scalar_t2 *>(&minus_one));
      return *reinterpret_cast<uint32_t *>(&r);
    }
  } else
  if constexpr (SourceType::kIsLut) {
    static_assert(!kHasZeroPoint);
    if constexpr (std::is_same<TargetType, Int8>::value) {
      static_assert(SourceType::kLutId == 2);
      // Gather the four nibble selectors from the byte lanes. Each output byte
      // is the exact signed IQ4_NL level in the order expected by INT8 MMA.
      const uint32_t indices = (val & 0xFu) | ((val >> 4) & 0xF0u)
                               | ((val >> 8) & 0xF00u) | ((val >> 12) & 0xF000u);
      const uint32_t low_indices = indices & 0x7777u;
      const uint32_t low = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, low_indices);
      const uint32_t high = __byte_perm(0x26190D01u, 0x71594535u, low_indices);
      return __byte_perm(low, high, 0x3210u | ((indices & 0x8888u) >> 1));
    } else {
      static_assert(TargetType::kIsFloatingPointType && TargetType::kBits == 16);
      if constexpr (SourceType::kLutId == 2) {
        return iq4nl_to_f16<TargetType>(val);
      } else {
        return lut7_to_f16<TargetType>(val);
      }
    }
  } else
  if constexpr (std::is_same<SourceType, TargetType>::value) {
    static_assert(!kHasZeroPoint);
    return val;
  } else if constexpr (SourceType::kIsFloatingPointType && TargetType::kIsFloatingPointType) {
    static_assert(!kHasZeroPoint || (kIsFpZeroPoint && SourceType::kExponentBits == 0));
    return fp_to_fp<SourceType, TargetType>(val);
  } else if constexpr (TargetType::kIsFloatingPointType) {
    static_assert(SourceType::kIsIntegerType && !SourceType::kIsSigned);
    if constexpr (TargetType::kBits == 16 && !kHasZeroPoint && SourceType::kBits <= TargetType::kMantissaBits) {
      return uint_to_f16<SourceType, TargetType, kHasZeroPoint, kIsFpZeroPoint>(val, zp_val);
    } else if constexpr (TargetType::kBits == 16 && kHasZeroPoint && SourceType::kBits <= TargetType::kMantissaBits - 1) {
      return uint_to_f16<SourceType, TargetType, kHasZeroPoint, kIsFpZeroPoint>(val, zp_val);
    } else {
      return normalized_uint_to_fp<SourceType, TargetType, kHasZeroPoint, kIsFpZeroPoint>(val, zp_val);
    }
  } else if constexpr (TargetType::kIsIntegerType) {
    if constexpr (SourceType::kIsFloatingPointType) {
      static_assert(SourceType::kExponentBits == 0 && !kHasZeroPoint);
      static_assert(SourceType::kBits < TargetType::kBits);
      static_assert(std::is_same<TargetType, Int8>::value);
      constexpr uint32_t one = 0x01010101u;
      constexpr uint32_t sign_mask = one << (TargetType::kBits - 1);
      constexpr uint32_t magnitude_mask = (one << SourceType::kMantissaBits) - one;
      uint32_t magnitude = val & magnitude_mask;
      uint32_t has_magnitude = ((magnitude | sign_mask) - one) & sign_mask;
      uint32_t negative = (val >> SourceType::kMantissaBits) & (has_magnitude >> (TargetType::kBits - 1));
      return (magnitude - negative) ^ (negative * ((1u << TargetType::kBits) - 1));
    } else {
      return uint_to_int<SourceType, TargetType, kHasZeroPoint>(val, zp_val);
    }
  };
};


template <class SourceType, class TargetType>
CUDA_INLINE uint32_t dequant_single_zero_point(uint32_t &qzp_val) {
  constexpr uint32_t one = TargetType::kBits == 16 ? 0x00010001 : (TargetType::kBits == 8 ? 0x01010101 : 0x11111111);
  constexpr uint32_t mask = (1 << SourceType::kBits) - 1;

  if constexpr (SourceType::kIsIntegerType && !SourceType::kIsSigned) {
    if constexpr (std::is_same<TargetType, Float16>::value) {
      return (qzp_val & mask) * one + 0x64006400;
    } else if constexpr (std::is_same<TargetType, BFloat16>::value && SourceType::kBits <= 6) {
      return (qzp_val & mask) * one + 0x43004300;
    } else if constexpr (TargetType::kIsIntegerType) {
      return (qzp_val & mask) * one;
    } else {
      return (qzp_val & mask);
    }
  }

  return 0;
};

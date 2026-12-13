#pragma once

#include <humming/utils/all.cuh>


constexpr uint32_t get_dtype_id(
    uint32_t base_type_id, bool is_signed,
    uint32_t num_bits, uint32_t exponent_bits, uint32_t mantissa_bits) {

  uint32_t dtype_id = base_type_id * 10000000 + is_signed * 1000000;
  dtype_id += num_bits * 10000 + exponent_bits * 100 + mantissa_bits;
  return dtype_id;
}


template <bool kIsSigned_, uint32_t kNumBits_>
class IntegerType {
public:
  static constexpr bool kIsIntegerType = true;
  static constexpr bool kIsFloatingPointType = false;
  static constexpr bool kIsSigned = kIsSigned_;
  static constexpr uint32_t kBits = kNumBits_;
  static constexpr uint32_t kNumBits = kNumBits_;
  static constexpr uint32_t kId = get_dtype_id(1, kIsSigned, kNumBits_, 0, 0);
  static constexpr bool kIsLut = false;  // lab: codebook types override this
  static constexpr bool kIsSignBinary = false;  // Alex_C.T: 1-bit +-1 types override this
  static constexpr bool kIsAlexctIq4xsHeader = false;  // Alex_C.T: IQ4_XS header bytes override this
};

template <uint32_t kNumBits_, uint32_t kExponentBits_, uint32_t kMantissaBits_>
class FloatingPointType {
public:
  static constexpr bool kIsIntegerType = false;
  static constexpr bool kIsFloatingPointType = true;
  static constexpr uint32_t kBits = kNumBits_;
  static constexpr uint32_t kNumBits = kNumBits_;
  static constexpr uint32_t kSignBits = kNumBits_ - kExponentBits_ - kMantissaBits_;
  static_assert(kSignBits == 0 || kSignBits == 1);
  static constexpr bool kIsSigned = kSignBits != 0;
  static constexpr uint32_t kExponentBits = kExponentBits_;
  static constexpr uint32_t kMantissaBits = kMantissaBits_;
  static constexpr uint32_t kId = get_dtype_id(2, kIsSigned, kNumBits_, kExponentBits, kMantissaBits);
  static constexpr bool kIsLut = false;
  static constexpr bool kIsSignBinary = false;
  static constexpr bool kIsAlexctIq4xsHeader = false;
};

using UInt1 = IntegerType<false, 1>;
using UInt2 = IntegerType<false, 2>;
using UInt3 = IntegerType<false, 3>;
using UInt4 = IntegerType<false, 4>;
using UInt5 = IntegerType<false, 5>;
using UInt6 = IntegerType<false, 6>;
using UInt7 = IntegerType<false, 7>;
using UInt8 = IntegerType<false, 8>;

using Int2 = IntegerType<true, 2>;
using Int3 = IntegerType<true, 3>;
using Int4 = IntegerType<true, 4>;
using Int5 = IntegerType<true, 5>;
using Int6 = IntegerType<true, 6>;
using Int7 = IntegerType<true, 7>;
using Int8 = IntegerType<true, 8>;
using Int32 = IntegerType<true, 32>;

using Sign = FloatingPointType<1, 0, 0>;
using Float2E0M1 = FloatingPointType<2, 0, 1>;
using Float3E0M2 = FloatingPointType<3, 0, 2>;
using Float4E0M3 = FloatingPointType<4, 0, 3>;
using Float5E0M4 = FloatingPointType<5, 0, 4>;
using Float6E0M5 = FloatingPointType<6, 0, 5>;
using Float7E0M6 = FloatingPointType<7, 0, 6>;
using Float8E0M7 = FloatingPointType<8, 0, 7>;
using Float4E2M1 = FloatingPointType<4, 2, 1>;
using Float6E3M2 = FloatingPointType<6, 3, 2>;
using Float6E2M3 = FloatingPointType<6, 2, 3>;
using Float8E3M4 = FloatingPointType<8, 3, 4>;
using Float8E4M3 = FloatingPointType<8, 4, 3>;
using Float8E5M2 = FloatingPointType<8, 5, 2>;
using Float8E5M3 = FloatingPointType<8, 5, 3>;
using Float16 = FloatingPointType<16, 5, 10>;
using BFloat16 = FloatingPointType<16, 8, 7>;
using Float32 = FloatingPointType<32, 8, 23>;

using Float8E8M0 = FloatingPointType<8, 8, 0>;


// lab (AS1 2026-11-22): 4-bit codebook weight, laid out exactly like UInt4 (indices 0..15); dequant = table lookup.
class Iq4nl7Type : public IntegerType<false, 4> {
public:
  static constexpr uint32_t kLutId = 1;
  static constexpr uint32_t kId = get_dtype_id(3, false, 4, 0, 7);
  static constexpr bool kIsLut = true;
};

// lab (AS1 2026-11-22): exact llama.cpp IQ4_NL levels as f16/bf16 tables (UInt4 layout).
class Iq4nlType : public IntegerType<false, 4> {
public:
  static constexpr uint32_t kId = get_dtype_id(3, false, 4, 0, 8);
  static constexpr bool kIsLut = true;
  static constexpr uint32_t kLutId = 2;
};

// Alex_C.T (AS1 2026-12-12): 1-bit sign-binary weight, UInt1 layout; bit b -> level 2b - 1 (-1, +1), weight = level * scale.
class AlexCT_Bin1Type : public IntegerType<false, 1> {
public:
  static constexpr uint32_t kId = get_dtype_id(3, false, 1, 0, 1);
  static constexpr bool kIsSignBinary = true;
};

// Alex_C.T (2026-12-13): IQ4_XS group scales kept as their GGUF super-block header (4.25 bits per weight).
// One byte per 32-weight group: group g holds byte g % 8 of its 256-weight super-block's header
// (bytes 0-1 d fp16, 2-3 scales_h, 4-7 scales_l). The S2R loader gathers the super-block's rows and the
// mainloop decodes scale = d * (ls - 32) exactly in fp32.
class AlexCT_Iq4xsHdrType : public IntegerType<false, 8> {
public:
  static constexpr uint32_t kId = get_dtype_id(3, false, 8, 0, 6);
  static constexpr bool kIsAlexctIq4xsHeader = true;
};

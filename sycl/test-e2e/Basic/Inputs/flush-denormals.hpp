// Shared checks for the flush-denormals tests.
//
// A kernel computes Out[I] = In[I] * Mul[I] on the inputs below, in one
// floating-point type T (float, sycl::half or double). Each input is chosen so
// that the result tells whether the device kept denormals of T (IEEE) or
// treated them as zero, which is what -fdenormal-fp-math=preserve-sign allows:
//  - FTZ: +-Min * 0.5, where Min is the smallest normal number, is a denormal,
//    so a flushed result is a zero with the sign of the input.
//  - DAZ: +-MaxDenorm * 3.0 is a normal number, so it is zero only if the
//    denormal input was treated as zero.

#pragma once

#include <sycl/detail/core.hpp>
#include <sycl/half_type.hpp>
#include <sycl/usm.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace flush_denormals {

constexpr size_t N = 4;

// Bit patterns of the inputs and of the exact results for each type. The DAZ
// result is a tie between two normal numbers, rounded to even.
template <typename T> struct Traits;

template <> struct Traits<float> {
  using Bits = uint32_t;
  static constexpr Bits Sign = 0x80000000u;
  static constexpr Bits Min = 0x00800000u;       // FLT_MIN
  static constexpr Bits MaxDenorm = 0x007fffffu; // Largest denormal.
  static constexpr Bits MinOver2 = 0x00400000u;  // Min * 0.5 = 2^-127
  static constexpr Bits MaxDenormTimes3 = 0x013ffffeu;
  static std::vector<sycl::info::fp_config> config(const sycl::device &D) {
    return D.get_info<sycl::info::device::single_fp_config>();
  }
};

template <> struct Traits<sycl::half> {
  using Bits = uint16_t;
  static constexpr Bits Sign = 0x8000u;
  static constexpr Bits Min = 0x0400u;       // 2^-14
  static constexpr Bits MaxDenorm = 0x03ffu; // Largest denormal.
  static constexpr Bits MinOver2 = 0x0200u;  // Min * 0.5 = 2^-15
  static constexpr Bits MaxDenormTimes3 = 0x09feu;
  static std::vector<sycl::info::fp_config> config(const sycl::device &D) {
    return D.get_info<sycl::info::device::half_fp_config>();
  }
};

template <> struct Traits<double> {
  using Bits = uint64_t;
  static constexpr Bits Sign = 0x8000000000000000u;
  static constexpr Bits Min = 0x0010000000000000u;       // DBL_MIN
  static constexpr Bits MaxDenorm = 0x000fffffffffffffu; // Largest denormal.
  static constexpr Bits MinOver2 = 0x0008000000000000u;  // Min * 0.5 = 2^-1023
  static constexpr Bits MaxDenormTimes3 = 0x0027fffffffffffeu;
  static std::vector<sycl::info::fp_config> config(const sycl::device &D) {
    return D.get_info<sycl::info::device::double_fp_config>();
  }
};

template <typename T> T fromBits(typename Traits<T>::Bits B) {
  T V;
  std::memcpy(&V, &B, sizeof(V));
  return V;
}

template <typename T> typename Traits<T>::Bits toBits(T V) {
  typename Traits<T>::Bits B;
  std::memcpy(&B, &V, sizeof(B));
  return B;
}

// Runs Launch(Q, In, Mul, Out) on device memory holding the inputs above, then
// checks the results. Launch must submit the kernel and wait for it. Returns
// the number of failed checks.
template <typename T = float, typename LaunchT>
int runAndCheck(sycl::queue &Q, const char *Label, bool ExpectFlush,
                LaunchT Launch) {
  using Tr = Traits<T>;
  using Bits = typename Tr::Bits;

  std::cout << Label << ": expect denormals to be "
            << (ExpectFlush ? "flushed" : "kept") << "\n";

  // A device that does not support denormals of T cannot keep them. The
  // checks still run, so such a device fails; this note explains the failure.
  if (!ExpectFlush) {
    const std::vector<sycl::info::fp_config> Config =
        Tr::config(Q.get_device());
    if (std::find(Config.begin(), Config.end(),
                  sycl::info::fp_config::denorm) == Config.end())
      std::cout << "  warning: the device does not report denormal support "
                   "for this type (info::device::*_fp_config)\n";
  }

  const T InVals[N] = {fromBits<T>(Tr::Min), fromBits<T>(Tr::Min | Tr::Sign),
                       fromBits<T>(Tr::MaxDenorm),
                       fromBits<T>(Tr::MaxDenorm | Tr::Sign)};
  const T MulVals[N] = {T(0.5f), T(0.5f), T(3.0f), T(3.0f)};

  T *In = sycl::malloc_device<T>(N, Q);
  T *Mul = sycl::malloc_device<T>(N, Q);
  T *Out = sycl::malloc_device<T>(N, Q);
  Q.memcpy(In, InVals, sizeof(InVals));
  Q.memcpy(Mul, MulVals, sizeof(MulVals));
  Q.wait();

  Launch(Q, static_cast<const T *>(In), static_cast<const T *>(Mul), Out);

  T Results[N];
  Q.memcpy(Results, Out, sizeof(Results)).wait();

  sycl::free(In, Q);
  sycl::free(Mul, Q);
  sycl::free(Out, Q);

  constexpr int Digits = 2 * sizeof(Bits);
  int Failures = 0;
  auto Check = [&Failures](const char *Name, T Result, Bits Expected) {
    const Bits Got = toBits(Result);
    std::cout << "  " << Name << " = 0x" << std::hex << std::setw(Digits)
              << std::setfill('0') << uint64_t(Got) << std::dec;
    if (Got != Expected) {
      std::cout << "  <-- expected 0x" << std::hex << std::setw(Digits)
                << std::setfill('0') << uint64_t(Expected) << std::dec;
      ++Failures;
    }
    std::cout << "\n";
  };

  // A flushed result is a zero with the sign of the input.
  const Bits Zero = 0;
  Check("FTZ:  Min       * 0.5", Results[0], ExpectFlush ? Zero : Tr::MinOver2);
  Check("FTZ: -Min       * 0.5", Results[1],
        Bits(Tr::Sign | (ExpectFlush ? Zero : Tr::MinOver2)));
  Check("DAZ:  MaxDenorm * 3.0", Results[2],
        ExpectFlush ? Zero : Tr::MaxDenormTimes3);
  Check("DAZ: -MaxDenorm * 3.0", Results[3],
        Bits(Tr::Sign | (ExpectFlush ? Zero : Tr::MaxDenormTimes3)));

  std::cout << "  " << (Failures ? "FAIL" : "PASS") << "\n";
  return Failures;
}

} // namespace flush_denormals

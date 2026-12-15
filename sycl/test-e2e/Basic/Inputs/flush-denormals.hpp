// Shared checks for the flush-denormals tests.
//
// A kernel computes Out[I] = In[I] * Mul[I] on the inputs below. Each input is
// chosen so that the result tells whether the device kept denormals (IEEE) or
// treated them as zero, which is what -fdenormal-fp-math=preserve-sign allows:
//  - FTZ: +-FLT_MIN * 0.5 is the denormal +-2^-127, so a flushed result is a
//    zero with the sign of the input.
//  - DAZ: +-MaxDenorm * 3.0 is a normal number, so it is zero only if the
//    denormal input was treated as zero.

#pragma once

#include <sycl/detail/core.hpp>
#include <sycl/usm.hpp>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace flush_denormals {

constexpr size_t N = 4;

// Largest positive denormal, 0x007fffff.
constexpr float MaxDenorm = 0x1.fffffcp-127f;

constexpr float InVals[N] = {FLT_MIN, -FLT_MIN, MaxDenorm, -MaxDenorm};
constexpr float MulVals[N] = {0.5f, 0.5f, 3.0f, 3.0f};

inline uint32_t toBits(float F) {
  uint32_t B;
  std::memcpy(&B, &F, sizeof(B));
  return B;
}

inline bool supportsFloatDenorms(const sycl::device &D) {
  const std::vector<sycl::info::fp_config> Config =
      D.get_info<sycl::info::device::single_fp_config>();
  return std::find(Config.begin(), Config.end(),
                   sycl::info::fp_config::denorm) != Config.end();
}

// Runs Launch(Q, In, Mul, Out) on device memory holding the inputs above, then
// checks the results. Launch must submit the kernel and wait for it. Returns
// the number of failed checks.
template <typename LaunchT>
int runAndCheck(sycl::queue &Q, const char *Label, bool ExpectFlush,
                LaunchT Launch) {
  std::cout << Label << ": expect denormals to be "
            << (ExpectFlush ? "flushed" : "kept") << "\n";

  // A device that does not support single precision denormals cannot keep
  // them. The checks still run, so such a device fails; this note explains
  // the failure.
  if (!ExpectFlush && !supportsFloatDenorms(Q.get_device()))
    std::cout << "  warning: the device does not report float denormal "
                 "support (info::device::single_fp_config)\n";

  float *In = sycl::malloc_device<float>(N, Q);
  float *Mul = sycl::malloc_device<float>(N, Q);
  float *Out = sycl::malloc_device<float>(N, Q);
  Q.memcpy(In, InVals, sizeof(InVals));
  Q.memcpy(Mul, MulVals, sizeof(MulVals));
  Q.wait();

  Launch(Q, static_cast<const float *>(In), static_cast<const float *>(Mul),
         Out);

  float Results[N];
  Q.memcpy(Results, Out, sizeof(Results)).wait();

  sycl::free(In, Q);
  sycl::free(Mul, Q);
  sycl::free(Out, Q);

  int Failures = 0;
  auto Check = [&Failures](const char *Name, float Result, uint32_t Expected) {
    const uint32_t Bits = toBits(Result);
    std::cout << "  " << Name << " = 0x" << std::hex << std::setw(8)
              << std::setfill('0') << Bits << std::dec;
    if (Bits != Expected) {
      std::cout << "  <-- expected 0x" << std::hex << std::setw(8)
                << std::setfill('0') << Expected << std::dec;
      ++Failures;
    }
    std::cout << "\n";
  };

  // FTZ: the exact result is the denormal 2^-127.
  Check("FTZ:  FLT_MIN * 0.5", Results[0],
        ExpectFlush ? 0x00000000u : 0x00400000u);
  Check("FTZ: -FLT_MIN * 0.5", Results[1],
        ExpectFlush ? 0x80000000u : 0x80400000u);
  // DAZ: the exact result is a tie between two normal numbers, rounded to even.
  Check("DAZ:  denorm  * 3.0", Results[2],
        ExpectFlush ? 0x00000000u : 0x013ffffeu);
  Check("DAZ: -denorm  * 3.0", Results[3],
        ExpectFlush ? 0x80000000u : 0x813ffffeu);

  std::cout << "  " << (Failures ? "FAIL" : "PASS") << "\n";
  return Failures;
}

} // namespace flush_denormals

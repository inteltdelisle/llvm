// Check that kernels compiled with different -fdenormal-fp-math modes and
// linked into one program each keep their own mode. This file is compiled with
// ieee, Inputs/flush-denormals-mixed-ftz.cpp with preserve-sign.
//
// Each kernel does all of its floating-point work in its own translation unit:
// whose mode applies to a function called across translation units differs
// between targets, so it is not checked here.
//
// flush-denormals-aot-gpu.cpp and flush-denormals-aot-cpu.cpp also build these
// files for Intel AOT, where the device backend runs at link time.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}

// RUN: %{build} %{ieeeflags} -c -o %t.ieee.o
// RUN: %clangxx -fsycl %{sycl_target_opts} %{ftzflags} -c %S/Inputs/flush-denormals-mixed-ftz.cpp -o %t.ftz.o
// RUN: %clangxx -fsycl %{sycl_target_opts} %{ieeeflags} %t.ieee.o %t.ftz.o -o %t.out
// RUN: %{run} %t.out

// Without device code splitting, the two kernels must still be kept apart.
// RUN: %clangxx -fsycl %{sycl_target_opts} %{ftzflags} -fsycl-device-code-split=off %t.ieee.o %t.ftz.o -o %t.nosplit.out
// RUN: %{run} %t.nosplit.out

#include "Inputs/flush-denormals.hpp"

void launchFTZ(sycl::queue &Q, const float *In, const float *Mul, float *Out);

static void launchIEEE(sycl::queue &Q, const float *In, const float *Mul,
                       float *Out) {
  Q.parallel_for<class MixedKernelIEEE>(
       sycl::range<1>{flush_denormals::N},
       [=](sycl::id<1> I) { Out[I] = In[I] * Mul[I]; })
      .wait();
}

int main() {
  sycl::queue Q;
  int Failures = 0;
  Failures += flush_denormals::runAndCheck(Q, "ieee kernel", false, launchIEEE);
  Failures += flush_denormals::runAndCheck(Q, "preserve-sign kernel", true,
                                           launchFTZ);
  return Failures;
}

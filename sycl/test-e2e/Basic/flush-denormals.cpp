// Check that the denormal mode given to the device compilation with
// -fdenormal-fp-math is honoured by the device:
//  - ieee: denormal inputs and results are kept.
//  - preserve-sign: denormal inputs are treated as zero (DAZ) and denormal
//    results are flushed to a zero of the same sign (FTZ).
//
// The same RUN lines cover JIT and AOT: the lit configuration selects the
// device target. flush-denormals-aot-gpu.cpp and flush-denormals-aot-cpu.cpp
// also build this file for Intel AOT in every configuration.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}

// RUN: %{build} %{ieeeflags} -DEXPECT_FLUSH=false -o %t.ieee.out
// RUN: %{run} %t.ieee.out
// RUN: %{build} %{ftzflags} -DEXPECT_FLUSH=true -o %t.ftz.out
// RUN: %{run} %t.ftz.out

#include "Inputs/flush-denormals.hpp"

int main() {
  sycl::queue Q;
  return flush_denormals::runAndCheck(
      Q, "kernel", EXPECT_FLUSH,
      [](sycl::queue &Q, const float *In, const float *Mul, float *Out) {
        Q.parallel_for(sycl::range<1>{flush_denormals::N}, [=](sycl::id<1> I) {
           Out[I] = In[I] * Mul[I];
         }).wait();
      });
}

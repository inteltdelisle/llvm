// REQUIRES: aspect-fp16

// half version of flush-denormals.cpp. The mode of half is set by
// -fdenormal-fp-math, like the mode of float, but not by
// -fgpu-flush-denormals-to-zero, which only flushes float.
//
// The same RUN lines cover JIT and AOT: the lit configuration selects the
// device target. flush-denormals-half-aot-gpu.cpp and
// flush-denormals-half-aot-cpu.cpp also build this file for Intel AOT in
// every configuration.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}
// DEFINE: %{f32ftzflags} = %if cl_options %{/clang:-fgpu-flush-denormals-to-zero%} %else %{-fgpu-flush-denormals-to-zero%}

// RUN: %{build} %{ieeeflags} -DEXPECT_FLUSH=false -o %t.ieee.out
// RUN: %{run} %t.ieee.out
// RUN: %{build} %{ftzflags} -DEXPECT_FLUSH=true -o %t.ftz.out
// RUN: %{run} %t.ftz.out
// RUN: %{build} %{f32ftzflags} -DEXPECT_FLUSH=false -o %t.f32-ftz.out
// RUN: %{run} %t.f32-ftz.out

#include "Inputs/flush-denormals.hpp"

int main() {
  sycl::queue Q;
  return flush_denormals::runAndCheck<sycl::half>(
      Q, "half kernel", EXPECT_FLUSH,
      [](sycl::queue &Q, const sycl::half *In, const sycl::half *Mul,
         sycl::half *Out) {
        Q.parallel_for(sycl::range<1>{flush_denormals::N}, [=](sycl::id<1> I) {
           Out[I] = In[I] * Mul[I];
         }).wait();
      });
}

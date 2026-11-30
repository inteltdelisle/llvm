// Second translation unit of flush-denormals-mixed.cpp, compiled with
// -fdenormal-fp-math=preserve-sign.

#include "flush-denormals.hpp"

void launchFTZ(sycl::queue &Q, const float *In, const float *Mul, float *Out) {
  Q.parallel_for<class MixedKernelFTZ>(
       sycl::range<1>{flush_denormals::N},
       [=](sycl::id<1> I) { Out[I] = In[I] * Mul[I]; })
      .wait();
}

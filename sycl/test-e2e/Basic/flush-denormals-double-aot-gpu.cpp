// REQUIRES: ocloc, gpu, spir-family, aspect-fp64

// Intel GPU AOT builds of flush-denormals-double.cpp: the mode must reach
// ocloc.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}
// DEFINE: %{f32ftzflags} = %if cl_options %{/clang:-fgpu-flush-denormals-to-zero%} %else %{-fgpu-flush-denormals-to-zero%}
// DEFINE: %{aotbuild} = %clangxx -fsycl %aot_options

// RUN: %{aotbuild} %{ieeeflags} -DEXPECT_FLUSH=false %S/flush-denormals-double.cpp -o %t.ieee.out
// RUN: %{run} %t.ieee.out
// RUN: %{aotbuild} %{ftzflags} -DEXPECT_FLUSH=true %S/flush-denormals-double.cpp -o %t.ftz.out
// RUN: %{run} %t.ftz.out
// RUN: %{aotbuild} %{f32ftzflags} -DEXPECT_FLUSH=false %S/flush-denormals-double.cpp -o %t.f32-ftz.out
// RUN: %{run} %t.f32-ftz.out

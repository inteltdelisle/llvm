// REQUIRES: opencl-aot, cpu, spir-family, aspect-fp64

// Intel CPU AOT builds of flush-denormals-double.cpp: the mode must reach
// opencl-aot.
// CPU AOT targets the host ISA, so the builds run on the run system.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}
// DEFINE: %{f32ftzflags} = %if cl_options %{/clang:-fgpu-flush-denormals-to-zero%} %else %{-fgpu-flush-denormals-to-zero%}
// DEFINE: %{aotbuild} = %{run-aux} %clangxx -fsycl -fsycl-targets=spir64_x86_64

// RUN: %{aotbuild} %{ieeeflags} -DEXPECT_FLUSH=false %S/flush-denormals-double.cpp -o %t.ieee.out
// RUN: %{run} %t.ieee.out
// RUN: %{aotbuild} %{ftzflags} -DEXPECT_FLUSH=true %S/flush-denormals-double.cpp -o %t.ftz.out
// RUN: %{run} %t.ftz.out
// RUN: %{aotbuild} %{f32ftzflags} -DEXPECT_FLUSH=false %S/flush-denormals-double.cpp -o %t.f32-ftz.out
// RUN: %{run} %t.f32-ftz.out

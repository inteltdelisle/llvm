// REQUIRES: opencl-aot, cpu

// Intel CPU AOT build of flush-denormals.cpp: the mode must reach opencl-aot.
// CPU AOT targets the host ISA, so the builds run on the run system.

// UNSUPPORTED: target-native_cpu
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/20142

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}
// DEFINE: %{aotbuild} = %{run-aux} %clangxx -fsycl -fsycl-targets=spir64_x86_64

// RUN: %{aotbuild} %{ieeeflags} -DEXPECT_FLUSH=false %S/flush-denormals.cpp -o %t.ieee.out
// RUN: %{run} %t.ieee.out
// RUN: %{aotbuild} %{ftzflags} -DEXPECT_FLUSH=true %S/flush-denormals.cpp -o %t.ftz.out
// RUN: %{run} %t.ftz.out
// RUN: %{aotbuild} -Xclang -fdenormal-fp-math=preserve-sign -DEXPECT_FLUSH=true %S/flush-denormals.cpp -o %t.cc1-ftz.out
// RUN: %{run} %t.cc1-ftz.out
// RUN: %{aotbuild} %{ftzflags} -DEXPECT_FLUSH=true -c %S/flush-denormals.cpp -o %t.ftz.o
// RUN: %{aotbuild} %{ieeeflags} %t.ftz.o -o %t.ftz-link-ieee.out
// RUN: %{run} %t.ftz-link-ieee.out
// RUN: %{aotbuild} %{ieeeflags} -DEXPECT_FLUSH=false -c %S/flush-denormals.cpp -o %t.ieee.o
// RUN: %{aotbuild} %{ftzflags} %t.ieee.o -o %t.ieee-link-ftz.out
// RUN: %{run} %t.ieee-link-ftz.out

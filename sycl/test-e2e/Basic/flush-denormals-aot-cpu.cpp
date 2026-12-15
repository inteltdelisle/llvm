// REQUIRES: opencl-aot, cpu, spir-family

// Intel CPU AOT builds of flush-denormals.cpp and flush-denormals-mixed.cpp:
// the mode must reach opencl-aot.
// CPU AOT targets the host ISA, so the builds run on the run system.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}
// DEFINE: %{aotbuild} = %{run-aux} %clangxx -fsycl -fsycl-targets=spir64_x86_64

// RUN: %{aotbuild} %{ieeeflags} -DEXPECT_FLUSH=false %S/flush-denormals.cpp -o %t.ieee.out
// RUN: %{run} %t.ieee.out
// RUN: %{aotbuild} %{ftzflags} -DEXPECT_FLUSH=true %S/flush-denormals.cpp -o %t.ftz.out
// RUN: %{run} %t.ftz.out

// Kernels compiled with different modes and linked into one program, see
// flush-denormals-mixed.cpp. The device backend runs at link time, so the
// links also check that the flags given when linking do not change the mode
// of an object compiled with the other one.
// RUN: %{aotbuild} %{ieeeflags} -c %S/flush-denormals-mixed.cpp -o %t.mixed-ieee.o
// RUN: %{aotbuild} %{ftzflags} -c %S/Inputs/flush-denormals-mixed-ftz.cpp -o %t.mixed-ftz.o
// RUN: %{aotbuild} %{ieeeflags} %t.mixed-ieee.o %t.mixed-ftz.o -o %t.mixed.out
// RUN: %{run} %t.mixed.out
// RUN: %{aotbuild} %{ftzflags} -fsycl-device-code-split=off %t.mixed-ieee.o %t.mixed-ftz.o -o %t.mixed-nosplit.out
// RUN: %{run} %t.mixed-nosplit.out

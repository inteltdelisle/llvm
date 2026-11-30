// REQUIRES: ocloc, gpu, spir-family

// Intel GPU AOT build of flush-denormals.cpp: the mode must reach ocloc.

// DEFINE: %{ieeeflags} = %if cl_options %{/clang:-fdenormal-fp-math=ieee%} %else %{-fdenormal-fp-math=ieee%}
// DEFINE: %{ftzflags} = %if cl_options %{/clang:-fdenormal-fp-math=preserve-sign%} %else %{-fdenormal-fp-math=preserve-sign%}
// DEFINE: %{aotbuild} = %clangxx -fsycl %aot_options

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

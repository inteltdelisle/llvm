// Check how the denormal mode options of a SYCL device compilation for SPIR,
// -fdenormal-fp-math and -fdenormal-fp-math-f32, reach the SPIR-V denormal
// execution modes of each kernel.
//
// First, the mode is recorded as a denormal_fpenv attribute on every device
// function: kernels, the functions they call and SYCL_EXTERNAL functions.
// -fdenormal-fp-math sets the default pair of the attribute, which applies to
// every type, and -fdenormal-fp-math-f32 the float pair, which overrides it for
// float.
//
// Then CompileTimePropertiesPass, which clang runs at the start of the LLVM
// pipeline, turns the attribute of each kernel into execution modes: the
// default pair gives widths 64 and 16, the float pair width 32. Only check here
// that the pass runs in a real compilation and sees the attribute. How every
// attribute value maps to execution modes is covered by
// llvm/test/SYCLLowerIR/CompileTimePropertiesPass/denormal-fpenv-exec-mode.ll,
// and how every option value is spelled in the attribute by
// clang/test/CodeGen/denormalfpmode*.c.

// The attribute.
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign \
// RUN:   | FileCheck %s --check-prefixes=CHECK,FTZ
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math-f32=preserve-sign \
// RUN:   | FileCheck %s --check-prefixes=CHECK,IEEE-FTZ32
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign -fdenormal-fp-math-f32=ieee \
// RUN:   | FileCheck %s --check-prefixes=CHECK,FTZ-IEEE32

// The default for SPIR is IEEE, which is recorded by not adding the attribute.
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=CHECK --implicit-check-not=denormal_fpenv

// The execution modes, at -O0 and -O2: DenormFlushToZero (4460) for each
// flushed width, nothing for the SYCL_EXTERNAL function, which is not a kernel,
// and never DenormPreserve (4459).
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -O0 -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign \
// RUN:   | FileCheck %s --check-prefix=EXECMODE-FTZ \
// RUN:       --implicit-check-not='ptr @_Z8externalf, i32' \
// RUN:       --implicit-check-not='i32 4459'
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -O2 -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign \
// RUN:   | FileCheck %s --check-prefix=EXECMODE-FTZ \
// RUN:       --implicit-check-not='ptr @_Z8externalf, i32' \
// RUN:       --implicit-check-not='i32 4459'
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -O2 -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math-f32=preserve-sign \
// RUN:   | FileCheck %s --check-prefix=EXECMODE-IEEE-FTZ32 \
// RUN:       --implicit-check-not='ptr @_Z8externalf, i32' \
// RUN:       --implicit-check-not='i32 4459' \
// RUN:       --implicit-check-not='i32 4460, i32 64' \
// RUN:       --implicit-check-not='i32 4460, i32 16'
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -O2 -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign -fdenormal-fp-math-f32=ieee \
// RUN:   | FileCheck %s --check-prefix=EXECMODE-FTZ-IEEE32 \
// RUN:       --implicit-check-not='ptr @_Z8externalf, i32' \
// RUN:       --implicit-check-not='i32 4459' \
// RUN:       --implicit-check-not='i32 4460, i32 32'
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -O2 -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=EXECMODE-IEEE \
// RUN:       --implicit-check-not=spirv.ExecutionMode

#include "sycl.hpp"

float helper(float X) { return X * 0.5f; }

SYCL_EXTERNAL float external(float X) { return X * 0.25f; }

void foo(float *Val) {
  sycl::kernel_single_task<class Kernel>([=]() { *Val = helper(*Val); });
}

// CHECK-DAG: define {{.*}}spir_func {{.*}}@_Z8externalf({{.*}} #[[EXT:[0-9]+]]
// CHECK-DAG: define {{.*}}spir_kernel void @_ZTSZ3fooPfE6Kernel({{.*}} #[[KERNEL:[0-9]+]]
// CHECK-DAG: define {{.*}}spir_func void @_ZZ3fooPfENKUlvE_clEv({{.*}} #[[BODY:[0-9]+]]
// CHECK-DAG: define {{.*}}spir_func {{.*}}@_Z6helperf({{.*}} #[[HELPER:[0-9]+]]

// FTZ-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }
// FTZ-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }
// FTZ-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }
// FTZ-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }

// IEEE-FTZ32-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }
// IEEE-FTZ32-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }
// IEEE-FTZ32-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }
// IEEE-FTZ32-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }

// FTZ-IEEE32-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }
// FTZ-IEEE32-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }
// FTZ-IEEE32-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }
// FTZ-IEEE32-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }

// EXECMODE-FTZ: !spirv.ExecutionMode = !{
// EXECMODE-FTZ-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 64}
// EXECMODE-FTZ-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 32}
// EXECMODE-FTZ-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 16}

// EXECMODE-IEEE-FTZ32: !spirv.ExecutionMode = !{
// EXECMODE-IEEE-FTZ32: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 32}

// EXECMODE-FTZ-IEEE32: !spirv.ExecutionMode = !{
// EXECMODE-FTZ-IEEE32-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 64}
// EXECMODE-FTZ-IEEE32-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 16}

// EXECMODE-IEEE: define {{.*}}spir_kernel void @_ZTSZ3fooPfE6Kernel(

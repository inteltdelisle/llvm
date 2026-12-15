// Check that the denormal mode given to a SYCL device compilation for SPIR is
// recorded as a denormal_fpenv attribute on every device function: kernels,
// the functions they call and SYCL_EXTERNAL functions. CompileTimePropertiesPass,
// which clang runs at the start of the LLVM pipeline, then turns the attribute
// of each kernel into SPIR-V denormal execution modes.
//
// How each -fdenormal-fp-math / -fdenormal-fp-math-f32 value is spelled in the
// attribute is covered by clang/test/CodeGen/denormalfpmode*.c, and how each
// attribute value maps to execution modes by
// llvm/test/SYCLLowerIR/CompileTimePropertiesPass/denormal-fpenv-exec-mode.ll.
// Here, only check that the pass runs in a real compilation and sees the
// attribute.

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign \
// RUN:   | FileCheck %s --check-prefixes=CHECK,FTZ

// The default for SPIR is IEEE, which is recorded by not adding the attribute,
// so no denormal execution mode is emitted for it.
// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=CHECK --implicit-check-not=denormal_fpenv

// With the LLVM pipeline: the kernel gets DenormFlushToZero (4460) for every
// width, and the SYCL_EXTERNAL function, which is not a kernel, gets nothing.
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

// EXECMODE-FTZ: !spirv.ExecutionMode = !{
// EXECMODE-FTZ-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 64}
// EXECMODE-FTZ-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 32}
// EXECMODE-FTZ-DAG: !{ptr @_ZTSZ3fooPfE6Kernel, i32 4460, i32 16}

// EXECMODE-IEEE: define {{.*}}spir_kernel void @_ZTSZ3fooPfE6Kernel(

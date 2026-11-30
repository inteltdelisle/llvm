// Check that the denormal mode given to a SYCL device compilation for SPIR
// with -fdenormal-fp-math / -fdenormal-fp-math-f32 is recorded, unchanged, as
// a denormal_fpenv attribute on every device function: kernels, the functions
// they call and SYCL_EXTERNAL functions. sycl-post-link later derives the
// denormal mode of each device image from the attribute of its kernels.
//
// The default and an explicit ieee both mean IEEE, which is recorded by not
// adding the attribute.

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefixes=CHECK,FTZ-ALL

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math-f32=preserve-sign \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefixes=CHECK,FTZ-ONLY-F32

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=preserve-sign -fdenormal-fp-math-f32=ieee \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefixes=CHECK,FTZ-NOT-F32

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=positive-zero \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefixes=CHECK,PZERO

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=dynamic \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefixes=CHECK,DYN

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fdenormal-fp-math=ieee \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefix=CHECK --implicit-check-not=denormal_fpenv

// RUN: %clang_cc1 -internal-isystem %S/Inputs -triple spir64-unknown-unknown \
// RUN:   -fsycl-is-device -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   | FileCheck %s --allow-deprecated-dag-overlap --check-prefix=CHECK --implicit-check-not=denormal_fpenv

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

// FTZ-ALL-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }
// FTZ-ALL-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }
// FTZ-ALL-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }
// FTZ-ALL-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(preservesign){{.*}} }

// FTZ-ONLY-F32-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }
// FTZ-ONLY-F32-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }
// FTZ-ONLY-F32-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }
// FTZ-ONLY-F32-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(float: preservesign){{.*}} }

// FTZ-NOT-F32-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }
// FTZ-NOT-F32-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }
// FTZ-NOT-F32-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }
// FTZ-NOT-F32-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(preservesign, float: ieee){{.*}} }

// PZERO-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(positivezero){{.*}} }
// PZERO-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(positivezero){{.*}} }
// PZERO-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(positivezero){{.*}} }
// PZERO-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(positivezero){{.*}} }

// DYN-DAG: attributes #[[EXT]] = { {{.*}}denormal_fpenv(dynamic){{.*}} }
// DYN-DAG: attributes #[[KERNEL]] = { {{.*}}denormal_fpenv(dynamic){{.*}} }
// DYN-DAG: attributes #[[BODY]] = { {{.*}}denormal_fpenv(dynamic){{.*}} }
// DYN-DAG: attributes #[[HELPER]] = { {{.*}}denormal_fpenv(dynamic){{.*}} }

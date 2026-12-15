; Check that the denormal_fpenv attribute of SYCL kernels, set by
; -fdenormal-fp-math and -fdenormal-fp-math-f32, is converted to SPIR-V
; DenormFlushToZero execution modes, so that the device actually flushes
; denormals.
;
; A SPIR-V denormal execution mode applies to one floating-point width and
; covers both denormal inputs and results. The default denormal_fpenv pair maps
; to widths 64 and 16, the "float:" pair to width 32. For each width:
;  - inputs and results both flushed (preservesign or positivezero)
;                                  -> DenormFlushToZero
;    SPIR-V does not specify the sign of the flushed zero, so positivezero is
;    not guaranteed to give +0.
;  - ieee, dynamic, or only one of inputs and results flushed
;                                  -> nothing, the device default is unchanged
; Other rules:
;  - non-kernel functions          -> nothing, execution modes are per entry
;                                     point
;  - explicit sycl-floating-point-control property -> the property wins, no
;                                     modes are derived from the attribute

; RUN: opt -passes=compile-time-properties %s -S -o %t.ll
; RUN: FileCheck %s --input-file %t.ll
; RUN: FileCheck %s --input-file %t.ll --check-prefix=NEG

; -fdenormal-fp-math=preserve-sign: every width.
define spir_kernel void @KernelFTZ() #0 {
entry:
  ret void
}

; -fdenormal-fp-math-f32=preserve-sign: 32 only.
define spir_kernel void @KernelIEEEFTZ32() #1 {
entry:
  ret void
}

; -fdenormal-fp-math=preserve-sign -fdenormal-fp-math-f32=ieee: 64 and 16.
define spir_kernel void @KernelFTZIEEE32() #2 {
entry:
  ret void
}

; -fdenormal-fp-math=positive-zero: every width.
define spir_kernel void @KernelPZero() #3 {
entry:
  ret void
}

; Results and inputs flushed with different sign modes: still flushed.
define spir_kernel void @KernelFTZPZero() #4 {
entry:
  ret void
}

; Dynamic, except for f32: 32 only.
define spir_kernel void @KernelDynFTZ32() #5 {
entry:
  ret void
}

; Explicit IEEE.
define spir_kernel void @KernelIEEE() #6 {
entry:
  ret void
}

; No attribute: IEEE, which is the default.
define spir_kernel void @KernelDefault() {
entry:
  ret void
}

; -fdenormal-fp-math=dynamic.
define spir_kernel void @KernelDynamic() #7 {
entry:
  ret void
}

; Only results flushed: SPIR-V cannot express it.
define spir_kernel void @KernelOutputOnly() #8 {
entry:
  ret void
}

; Only inputs flushed: SPIR-V cannot express it.
define spir_kernel void @KernelInputOnly() #9 {
entry:
  ret void
}

; Same attribute as @KernelFTZ, but not an entry point: SPIR-V execution modes
; only apply to entry points, so nothing is emitted for it.
define spir_func void @NotAKernel() #0 {
entry:
  ret void
}

; Kernel with an explicit sycl-floating-point-control property
; (33 = round_to_nearest | denorm_d_allow).
define spir_kernel void @KernelFPControl() #10 {
entry:
  ret void
}

; CHECK: !spirv.ExecutionMode = !{
; CHECK-DAG: !{ptr @KernelFTZ, i32 [[FTZ:4460]], i32 64}
; CHECK-DAG: !{ptr @KernelFTZ, i32 [[FTZ]], i32 32}
; CHECK-DAG: !{ptr @KernelFTZ, i32 [[FTZ]], i32 16}
; CHECK-DAG: !{ptr @KernelIEEEFTZ32, i32 [[FTZ]], i32 32}
; CHECK-DAG: !{ptr @KernelFTZIEEE32, i32 [[FTZ]], i32 64}
; CHECK-DAG: !{ptr @KernelFTZIEEE32, i32 [[FTZ]], i32 16}
; CHECK-DAG: !{ptr @KernelPZero, i32 [[FTZ]], i32 64}
; CHECK-DAG: !{ptr @KernelPZero, i32 [[FTZ]], i32 32}
; CHECK-DAG: !{ptr @KernelPZero, i32 [[FTZ]], i32 16}
; CHECK-DAG: !{ptr @KernelFTZPZero, i32 [[FTZ]], i32 64}
; CHECK-DAG: !{ptr @KernelFTZPZero, i32 [[FTZ]], i32 32}
; CHECK-DAG: !{ptr @KernelFTZPZero, i32 [[FTZ]], i32 16}
; CHECK-DAG: !{ptr @KernelDynFTZ32, i32 [[FTZ]], i32 32}
; CHECK-DAG: !{ptr @KernelFPControl, i32 [[RTE:4462]], i32 64}
; CHECK-DAG: !{ptr @KernelFPControl, i32 [[RTE]], i32 32}
; CHECK-DAG: !{ptr @KernelFPControl, i32 [[RTE]], i32 16}
; CHECK-DAG: !{ptr @KernelFPControl, i32 [[DENORM_PRESERVE:4459]], i32 64}

; Modes that must not be derived from denormal_fpenv.
; NEG-NOT: !{ptr @KernelIEEEFTZ32, i32 {{[0-9]+}}, i32 64}
; NEG-NOT: !{ptr @KernelIEEEFTZ32, i32 {{[0-9]+}}, i32 16}
; NEG-NOT: !{ptr @KernelFTZIEEE32, i32 {{[0-9]+}}, i32 32}
; NEG-NOT: !{ptr @KernelDynFTZ32, i32 {{[0-9]+}}, i32 64}
; NEG-NOT: !{ptr @KernelDynFTZ32, i32 {{[0-9]+}}, i32 16}
; NEG-NOT: !{ptr @KernelIEEE,
; NEG-NOT: !{ptr @KernelDefault,
; NEG-NOT: !{ptr @KernelDynamic,
; NEG-NOT: !{ptr @KernelOutputOnly,
; NEG-NOT: !{ptr @KernelInputOnly,
; NEG-NOT: !{ptr @NotAKernel,
; NEG-NOT: !{ptr @KernelFPControl, i32 4460,
; NEG-NOT: !{ptr @KernelFPControl, i32 4459, i32 {{32|16}}}

attributes #0 = { denormal_fpenv(preservesign) }
attributes #1 = { denormal_fpenv(float: preservesign) }
attributes #2 = { denormal_fpenv(preservesign, float: ieee) }
attributes #3 = { denormal_fpenv(positivezero) }
attributes #4 = { denormal_fpenv(preservesign|positivezero) }
attributes #5 = { denormal_fpenv(dynamic, float: preservesign) }
attributes #6 = { denormal_fpenv(ieee) }
attributes #7 = { denormal_fpenv(dynamic) }
attributes #8 = { denormal_fpenv(preservesign|ieee) }
attributes #9 = { denormal_fpenv(ieee|preservesign) }
attributes #10 = { denormal_fpenv(preservesign) "sycl-floating-point-control"="33" }

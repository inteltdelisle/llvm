// Check how the driver passes -fdenormal-fp-math and -fgpu-flush-denormals-to-zero
// to the SYCL device and host compilations. The device compilation records the mode on its functions, and
// the SPIR-V denormal execution modes of each kernel are derived from it, so
// this is what decides whether the device flushes denormals.

// The mode applies to both the device and the host compilation.
// RUN: %clangxx -### -fsycl -fdenormal-fp-math=preserve-sign -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-FTZ
// RUN: %clangxx -### -fsycl --offload-new-driver \
// RUN:   -fdenormal-fp-math=preserve-sign -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-FTZ
// RUN: %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fdenormal-fp-math=preserve-sign -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-FTZ
// RUN: %clang_cl -### -fsycl /clang:-fdenormal-fp-math=preserve-sign -c -- %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-FTZ

// The last flag wins.
// RUN: %clangxx -### -fsycl -fdenormal-fp-math=ieee \
// RUN:   -fdenormal-fp-math=preserve-sign -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-FTZ
// RUN: %clangxx -### -fsycl -fdenormal-fp-math=preserve-sign \
// RUN:   -fdenormal-fp-math=ieee -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE,HOST-IEEE

// -Xsycl-target-frontend only applies to the device compilation.
// RUN: %clangxx -### -fsycl \
// RUN:   -Xsycl-target-frontend -fdenormal-fp-math=preserve-sign -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-IEEE

// -fgpu-flush-denormals-to-zero (and its alias -fcuda-flush-denormals-to-zero)
// flushes f32 only, through -fdenormal-fp-math-f32, which is not a driver
// option. It also applies to both compilations, and is ordered with
// -fdenormal-fp-math: the last one decides the f32 mode.
// RUN: %clangxx -### -fsycl -fgpu-flush-denormals-to-zero -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE-FTZ32,HOST-IEEE-FTZ32
// RUN: %clangxx -### -fsycl --offload-new-driver \
// RUN:   -fgpu-flush-denormals-to-zero -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE-FTZ32,HOST-IEEE-FTZ32
// RUN: %clangxx -### -fsycl -fcuda-flush-denormals-to-zero -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE-FTZ32,HOST-IEEE-FTZ32
// RUN: %clang_cl -### -fsycl /clang:-fgpu-flush-denormals-to-zero -c -- %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE-FTZ32,HOST-IEEE-FTZ32
// RUN: %clangxx -### -fsycl -fdenormal-fp-math=ieee \
// RUN:   -fgpu-flush-denormals-to-zero -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE-FTZ32,HOST-IEEE-FTZ32
// RUN: %clangxx -### -fsycl -fgpu-flush-denormals-to-zero \
// RUN:   -fdenormal-fp-math=ieee -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE,HOST-IEEE
// RUN: %clangxx -### -fsycl -fdenormal-fp-math=preserve-sign \
// RUN:   -fgpu-flush-denormals-to-zero -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-FTZ,HOST-FTZ
// RUN: %clangxx -### -fsycl \
// RUN:   -Xsycl-target-frontend -fgpu-flush-denormals-to-zero -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE-FTZ32,HOST-IEEE

// The default and an explicit ieee are both IEEE, which is not passed on.
// Fast-math options do not change the denormal mode.
// RUN: %clangxx -### -fsycl -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE,HOST-IEEE
// RUN: %clangxx -### -fsycl -fdenormal-fp-math=ieee -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE,HOST-IEEE
// RUN: %clangxx -### -fsycl -ffast-math -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE,HOST-IEEE
// RUN: %clangxx -### -fsycl -ffp-model=fast -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=DEV-IEEE,HOST-IEEE

// DEV-FTZ: "-cc1"{{.*}} "-triple" "spir64-unknown-unknown"{{.*}} "-fsycl-is-device"{{.*}} "-fdenormal-fp-math=preserve-sign,preserve-sign"
// DEV-IEEE: "-cc1"{{.*}} "-triple" "spir64-unknown-unknown"
// DEV-IEEE-NOT: -fdenormal-fp-math
// DEV-IEEE-SAME: {{$}}
// DEV-IEEE-FTZ32: "-cc1"{{.*}} "-triple" "spir64-unknown-unknown"{{.*}} "-fsycl-is-device"
// DEV-IEEE-FTZ32-NOT: "-fdenormal-fp-math=
// DEV-IEEE-FTZ32-SAME: "-fdenormal-fp-math-f32=preserve-sign,preserve-sign"
// HOST-FTZ: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-fdenormal-fp-math=preserve-sign,preserve-sign"
// HOST-IEEE: "-cc1"{{.*}} "-fsycl-is-host"
// HOST-IEEE-NOT: -fdenormal-fp-math
// HOST-IEEE-SAME: {{$}}
// HOST-IEEE-FTZ32: "-cc1"{{.*}} "-fsycl-is-host"
// HOST-IEEE-FTZ32-NOT: "-fdenormal-fp-math=
// HOST-IEEE-FTZ32-SAME: "-fdenormal-fp-math-f32=preserve-sign,preserve-sign"

// RUN: kgen-opt -lower-future-state-machines -split-input-file %s | FileCheck %s
// RUN: kgen-opt -lower-future-state-machines --lower-to-llvm -split-input-file %s | FileCheck %s --check-prefix=LLVM

// Slice 1 test: Two sequential suspension points + conditional branch + unused arg.
// Verifies:
//   - Zero heap allocation (no pop.aligned_alloc)
//   - Flat value-typed state struct: (i32 state, live locals...), unused arg omitted
//   - _init returns state struct by value (pure LLVM, no unrealized casts)
//   - _poll takes (%self, %ctx) and returns Poll[i64] = !kgen.struct<(i1, scalar<si64>)>
//   - _drop transitions state to Done (3)
//   - LowerSuspensionPoints lowers to llvm.switch with Poll.Pending/Poll.Ready returns and trap on Done

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

kgen.func @step1(%arg0: !kgen.scalar<si64>) -> !kgen.scalar<si64> {
  %c1 = kgen.param.constant : !kgen.scalar<si64> = <1>
  %r = pop.add %arg0, %c1 : !kgen.scalar<si64>
  hlcf.return %r : !kgen.scalar<si64>
}
kgen.func @step2(%arg0: !kgen.scalar<si64>, %arg1: !kgen.scalar<si64>) -> !kgen.scalar<si64> {
  %r = pop.add %arg0, %arg1 : !kgen.scalar<si64>
  hlcf.return %r : !kgen.scalar<si64>
}

// CHECK-NOT: pop.aligned_alloc
// CHECK-LABEL: kgen.func @two_step_init(%arg0: !kgen.scalar<si64>, %arg1: !kgen.scalar<si64>, %arg2: !kgen.scalar<bool>) -> !kgen.struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>, scalar<bool>)>
// CHECK:         kgen.struct.create({{.*}}, %arg0, %arg2)
// CHECK:         hlcf.return

// CHECK-LABEL: kgen.func @two_step_poll(%arg0: !kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>, scalar<bool>)>>, %arg1: !kgen.pointer<none>) -> !kgen.struct<(i1, scalar<si64>)>
// CHECK:         co.suspend
// CHECK:         <state = 1>
// CHECK:         co.suspend
// CHECK:         <state = 2>
// CHECK:         kgen.struct.create
// CHECK:         hlcf.return
// CHECK:         } <coroutineType = {{.*}}> attributes {futurePoll}

// CHECK-LABEL: kgen.func @two_step_drop(%arg0: !kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>, scalar<bool>)>>)
// CHECK:         kgen.param.constant: i32 = <3>
// CHECK:         pop.store

// LLVM-NOT:    unrealized_conversion_cast
// LLVM-LABEL:  llvm.func internal @two_step_init
// LLVM:          llvm.return
// LLVM-LABEL:  llvm.func internal @two_step_poll
// LLVM:          llvm.switch %{{.*}} : i32, ^bb{{.*}} [
// LLVM:            1: ^bb{{.*}}
// LLVM:            2: ^bb{{.*}}
// LLVM:            0: ^bb{{.*}}
// LLVM:          ]
// LLVM:          llvm.intr.trap
// LLVM:          llvm.unreachable
// LLVM-LABEL:  llvm.func internal @two_step_drop
// LLVM:          llvm.store

kgen.func @two_step(%x: !kgen.scalar<si64>, %unused: !kgen.scalar<si64>, %flag: !kgen.scalar<bool>) async -> !kgen.scalar<si64> {
  %a = kgen.call @step1(%x) : (!kgen.scalar<si64>) -> !kgen.scalar<si64>
  co.suspend {
    co.suspend.end
  }
  %b = hlcf.if %flag -> !kgen.scalar<si64> {
    %v = kgen.call @step2(%a, %a) : (!kgen.scalar<si64>, !kgen.scalar<si64>) -> !kgen.scalar<si64>
    hlcf.yield %v : !kgen.scalar<si64>
  } else {
    hlcf.yield %a : !kgen.scalar<si64>
  }
  co.suspend {
    co.suspend.end
  }
  hlcf.return %b : !kgen.scalar<si64>
} attributes {future_sm}

}

// RUN: kgen-opt -lower-future-state-machines -split-input-file %s | FileCheck %s

// Case 1: Holding a pointer to a local across `co.suspend` creates a
// self-referential state machine -> tagged `selfReferential` (must be pinned /
// `not Movable` and emplaced via `BoxedTask.emplace`).

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-LABEL: kgen.func @borrows_local_init
// CHECK:         } attributes {selfReferential}
// CHECK-LABEL: kgen.func @borrows_local_poll
// CHECK:         } <coroutineType = {{.*}}> attributes {futurePoll, selfReferential}

kgen.func @borrows_local(%x: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %local = pop.stack_allocation 1 x !kgen.scalar<si64>
  %ptr_holder = pop.stack_allocation 1 x !kgen.pointer<scalar<si64>>
  pop.store %x, %local : !kgen.pointer<scalar<si64>>
  pop.store %local, %ptr_holder : !kgen.pointer<pointer<scalar<si64>>>
  co.suspend {
    co.suspend.end
  }
  %p = pop.load %ptr_holder : !kgen.pointer<pointer<scalar<si64>>>
  %v = pop.load %p : !kgen.pointer<scalar<si64>>
  hlcf.return %v : !kgen.scalar<si64>
} attributes {future_sm}

}

// -----

// Case 2: No local pointer stored across `co.suspend` -> freely Movable
// (NOT tagged `selfReferential`).

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-NOT:   selfReferential
// CHECK-LABEL: kgen.func @movable_future_init
// CHECK-LABEL: kgen.func @movable_future_poll
// CHECK:         } <coroutineType = {{.*}}> attributes {futurePoll}

kgen.func @movable_future(%x: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %local = pop.stack_allocation 1 x !kgen.scalar<si64>
  pop.store %x, %local : !kgen.pointer<scalar<si64>>
  co.suspend {
    co.suspend.end
  }
  %v = pop.load %local : !kgen.pointer<scalar<si64>>
  hlcf.return %v : !kgen.scalar<si64>
} attributes {future_sm}

}

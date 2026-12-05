// RUN: kgen-opt -lower-future-state-machines -split-input-file %s | FileCheck %s
// RUN: kgen-opt -lower-future-state-machines --lower-to-llvm -split-input-file %s | FileCheck %s --check-prefix=LLVM

// Slice 2 test:
//   1. `@inner_count(n)`: loop across `co.suspend` summing 1..n across n suspends.
//   2. `@outer_nested(a, b)`: inline-awaits `@inner_count(a)` then `@inner_count(b)`
//      with ZERO heap allocation (both child state structs embedded inline in
//      `@outer_nested`'s state struct) and per-state child cancellation in
//      `@outer_nested_drop`.

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-NOT: pop.aligned_alloc

// --- 1. Loop across suspension points ---
// CHECK-LABEL: kgen.func @inner_count_init(%arg0: !kgen.scalar<si64>) -> !kgen.struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>
// CHECK-LABEL: kgen.func @inner_count_poll
// CHECK:         co.suspend
// CHECK:         <state = 1>
// CHECK-LABEL: kgen.func @inner_count_drop

// LLVM-LABEL: llvm.func internal @inner_count_poll
// LLVM:         llvm.switch
// LLVM:         llvm.intr.trap

kgen.func @inner_count(%n: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %zero = kgen.param.constant : !kgen.scalar<si64> = <0>
  %one = kgen.param.constant : !kgen.scalar<si64> = <1>
  %i_ptr = pop.stack_allocation 1 x !kgen.scalar<si64>
  %acc_ptr = pop.stack_allocation 1 x !kgen.scalar<si64>
  pop.store %zero, %i_ptr : !kgen.pointer<scalar<si64>>
  pop.store %zero, %acc_ptr : !kgen.pointer<scalar<si64>>

  hlcf.loop "_count" {
    %i = pop.load %i_ptr : !kgen.pointer<scalar<si64>>
    %done = pop.cmp ge(%i, %n) : !kgen.scalar<si64>
    hlcf.if %done {
      hlcf.break "_count"
    } else {
      hlcf.yield
    }
    co.suspend {
      co.suspend.end
    }
    %i_cur = pop.load %i_ptr : !kgen.pointer<scalar<si64>>
    %i_next = pop.add %i_cur, %one : !kgen.scalar<si64>
    pop.store %i_next, %i_ptr : !kgen.pointer<scalar<si64>>
    %acc_cur = pop.load %acc_ptr : !kgen.pointer<scalar<si64>>
    %acc_next = pop.add %acc_cur, %i_next : !kgen.scalar<si64>
    pop.store %acc_next, %acc_ptr : !kgen.pointer<scalar<si64>>
    hlcf.continue
  }

  %final = pop.load %acc_ptr : !kgen.pointer<scalar<si64>>
  hlcf.return %final : !kgen.scalar<si64>
} attributes {future_sm}

// --- 2. Nested inline await + per-state cancellation ---
// CHECK-LABEL: kgen.func @outer_nested_init
// CHECK-LABEL: kgen.func @outer_nested_poll
// CHECK:         kgen.call @inner_count_init
// CHECK:         kgen.call @inner_count_poll
// CHECK:         <state = 1>
// CHECK:         kgen.call @inner_count_init
// CHECK:         kgen.call @inner_count_poll
// CHECK:         <state = 2>
// CHECK-LABEL: kgen.func @outer_nested_drop
// CHECK:         pop.cmp eq
// CHECK:         hlcf.if
// CHECK:           kgen.call @inner_count_drop
// CHECK:         pop.cmp eq
// CHECK:         hlcf.if
// CHECK:           kgen.call @inner_count_drop
// CHECK:         kgen.param.constant: i32 = <3>

// LLVM-LABEL: llvm.func internal @outer_nested_poll
// LLVM:         llvm.switch
// LLVM:         llvm.intr.trap
// LLVM-LABEL: llvm.func internal @outer_nested_drop
// LLVM:         llvm.call @inner_count_drop
// LLVM:         llvm.call @inner_count_drop

kgen.func @outer_nested(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  // Inline child 1: `await inner_count(a)`
  %c1_slot = pop.stack_allocation 1 x !kgen.struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>
  %c1_init = kgen.call @inner_count_init(%a) : (!kgen.scalar<si64>) -> !kgen.struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>
  pop.store %c1_init, %c1_slot : !kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>>
  %r1_ptr = pop.stack_allocation 1 x !kgen.scalar<si64>

  hlcf.loop "_await1" {
    %ctx = kgen.call @__future_ctx() : () -> !kgen.pointer<none>
    %p1 = kgen.call @inner_count_poll(%c1_slot, %ctx) : (!kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>>, !kgen.pointer<none>) -> !kgen.struct<(i1, scalar<si64>)>
    %ready1 = kgen.struct.extract %p1[0] : !kgen.struct<(i1, scalar<si64>)>
    %val1 = kgen.struct.extract %p1[1] : !kgen.struct<(i1, scalar<si64>)>
    %ready1_sb = pop.cast_from_builtin %ready1 : i1 to !kgen.scalar<bool>
    hlcf.if %ready1_sb {
      pop.store %val1, %r1_ptr : !kgen.pointer<scalar<si64>>
      hlcf.break "_await1"
    } else {
      hlcf.yield
    }
    co.suspend {
      kgen.call @__future_drop_target(%c1_slot) : (!kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>>) -> () {drop_fn = @inner_count_drop}
      co.suspend.end
    }
    hlcf.continue
  }

  // Inline child 2: `await inner_count(b)`
  %c2_slot = pop.stack_allocation 1 x !kgen.struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>
  %c2_init = kgen.call @inner_count_init(%b) : (!kgen.scalar<si64>) -> !kgen.struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>
  pop.store %c2_init, %c2_slot : !kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>>
  %r2_ptr = pop.stack_allocation 1 x !kgen.scalar<si64>

  hlcf.loop "_await2" {
    %ctx2 = kgen.call @__future_ctx() : () -> !kgen.pointer<none>
    %p2 = kgen.call @inner_count_poll(%c2_slot, %ctx2) : (!kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>>, !kgen.pointer<none>) -> !kgen.struct<(i1, scalar<si64>)>
    %ready2 = kgen.struct.extract %p2[0] : !kgen.struct<(i1, scalar<si64>)>
    %val2 = kgen.struct.extract %p2[1] : !kgen.struct<(i1, scalar<si64>)>
    %ready2_sb = pop.cast_from_builtin %ready2 : i1 to !kgen.scalar<bool>
    hlcf.if %ready2_sb {
      pop.store %val2, %r2_ptr : !kgen.pointer<scalar<si64>>
      hlcf.break "_await2"
    } else {
      hlcf.yield
    }
    co.suspend {
      kgen.call @__future_drop_target(%c2_slot) : (!kgen.pointer<struct<(i32, scalar<si64>, scalar<si64>, scalar<si64>)>>) -> () {drop_fn = @inner_count_drop}
      co.suspend.end
    }
    hlcf.continue
  }

  %r1 = pop.load %r1_ptr : !kgen.pointer<scalar<si64>>
  %r2 = pop.load %r2_ptr : !kgen.pointer<scalar<si64>>
  %sum = pop.add %r1, %r2 : !kgen.scalar<si64>
  hlcf.return %sum : !kgen.scalar<si64>
} attributes {future_sm}

}

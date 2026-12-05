// RUN: kgen-opt -lower-future-state-machines -split-input-file %s | FileCheck %s
// RUN: kgen-opt -lower-future-state-machines --lower-to-llvm -split-input-file %s | FileCheck %s --check-prefix=LLVM

// Slice 3 test 1: Heterogeneous non-overlapping allocations overlaid in `!pop.union`
// (different child struct sizes share the same union field with pointer bitcasts).

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-LABEL: kgen.func @hetero_union_init
// CHECK-SAME:    -> !kgen.struct<(i32, union<struct<(i32, scalar<si64>)>, struct<(i32, scalar<si64>, scalar<si64>)>>, scalar<si64>, scalar<si64>)>
// CHECK-LABEL: kgen.func @hetero_union_poll
// CHECK:         pop.pointer.bitcast
// CHECK:         pop.pointer.bitcast
// CHECK:         <state = 1>
// CHECK:         <state = 2>

// LLVM-NOT:    unrealized_conversion_cast
// LLVM-LABEL:  llvm.func internal @hetero_union_poll
// LLVM:          llvm.switch
// LLVM:          llvm.intr.trap

kgen.func @hetero_union(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  // Phase 1: small struct (16 bytes) live across suspend 1 only
  %s1 = pop.stack_allocation 1 x !kgen.struct<(i32, scalar<si64>)>
  %p1_val = kgen.struct.gep %s1[1] : <struct<(i32, scalar<si64>)>>
  pop.store %a, %p1_val : !kgen.pointer<scalar<si64>>
  co.suspend {
    co.suspend.end
  }
  %v1 = pop.load %p1_val : !kgen.pointer<scalar<si64>>

  // Phase 2: larger struct (24 bytes) live across suspend 2 only (disjoint from s1!)
  %s2 = pop.stack_allocation 1 x !kgen.struct<(i32, scalar<si64>, scalar<si64>)>
  %p2_val = kgen.struct.gep %s2[2] : <struct<(i32, scalar<si64>, scalar<si64>)>>
  %sum1 = pop.add %v1, %b : !kgen.scalar<si64>
  pop.store %sum1, %p2_val : !kgen.pointer<scalar<si64>>
  co.suspend {
    co.suspend.end
  }
  %v2 = pop.load %p2_val : !kgen.pointer<scalar<si64>>
  hlcf.return %v2 : !kgen.scalar<si64>
} attributes {future_sm}

}

// -----

// Slice 3 test 2: `lit.try` / `except` / `lit.try.raise` spanning `co.suspend`
// (suspends inside both `try` and `except`, raising across a resume boundary).

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-LABEL: kgen.func @try_across_suspend_init
// CHECK-LABEL: kgen.func @try_across_suspend_poll
// CHECK:         lit.try "try0"
// CHECK:           co.suspend
// CHECK:           <state = 1>
// CHECK:           lit.try.raise "try0" handler 0
// CHECK:         } except
// CHECK:           co.suspend
// CHECK:           <state = 2>
// CHECK:           hlcf.return
// CHECK:         } else
// CHECK:           hlcf.return

// LLVM-NOT:    unrealized_conversion_cast
// LLVM-LABEL:  llvm.func internal @try_across_suspend_poll
// LLVM:          llvm.switch
// LLVM:          llvm.intr.trap

kgen.func @try_across_suspend(%x: !kgen.scalar<si64>, %should_fail: !kgen.scalar<bool>) async -> !kgen.scalar<si64> {
  %c10 = kgen.param.constant : !kgen.scalar<si64> = <10>
  %c100 = kgen.param.constant : !kgen.scalar<si64> = <100>
  lit.try "try0" {
    %v = pop.add %x, %c10 : !kgen.scalar<si64>
    co.suspend {
      co.suspend.end
    }
    hlcf.if %should_fail {
      lit.try.raise "try0" handler 0 %v : !kgen.scalar<si64>
    } else {
      hlcf.yield
    }
    lit.try.yield
  } except (%e: !kgen.scalar<si64>) {
    co.suspend {
      co.suspend.end
    }
    %recovered = pop.add %e, %c100 : !kgen.scalar<si64>
    hlcf.return %recovered : !kgen.scalar<si64>
  } else {
    hlcf.return %x : !kgen.scalar<si64>
  }
  hlcf.unreachable
} attributes {future_sm}

}

// RUN: kgen-opt -lower-future-state-machines --lower-to-llvm -split-input-file -verify-diagnostics %s | FileCheck %s

// 1. Zero-suspend future: still reloads used args from `%self` and emits
//    llvm.switch with poll-after-done trap!

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-LABEL: llvm.func internal @zero_suspend_poll
// CHECK:         llvm.switch %{{.*}} : i32, ^bb{{.*}} [
// CHECK:           0: ^bb{{.*}}
// CHECK:         ]
// CHECK:         llvm.intr.trap
// CHECK:         llvm.unreachable

kgen.func @zero_suspend(%x: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %c1 = kgen.param.constant : !kgen.scalar<si64> = <1>
  %r = pop.add %x, %c1 : !kgen.scalar<si64>
  hlcf.return %r : !kgen.scalar<si64>
} attributes {future_sm}

}

// -----

// 2. Direct recursion is rejected with a clear diagnostic.

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// expected-error @+1 {{recursive '@__future' function would have infinite state size}}
kgen.func @self_rec(%x: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %c = co.invoke[(!kgen.scalar<si64>) async -> !kgen.scalar<si64>:@self_rec](%x)
  co.suspend { co.suspend.end }
  hlcf.return %x : !kgen.scalar<si64>
} attributes {future_sm}

}

// -----

// 3. Mutual recursion (A -> B -> A) is rejected with a clear diagnostic.

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

// expected-error @+1 {{recursive '@__future' function would have infinite state size}}
kgen.func @mut_a(%x: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %c = co.invoke[(!kgen.scalar<si64>) async -> !kgen.scalar<si64>:@mut_b](%x)
  co.suspend { co.suspend.end }
  hlcf.return %x : !kgen.scalar<si64>
} attributes {future_sm}

kgen.func @mut_b(%x: !kgen.scalar<si64>) async -> !kgen.scalar<si64> {
  %c = co.invoke[(!kgen.scalar<si64>) async -> !kgen.scalar<si64>:@mut_a](%x)
  co.suspend { co.suspend.end }
  hlcf.return %x : !kgen.scalar<si64>
} attributes {future_sm}

}

// -----

// 4. Calling `__future_ctx()` outside a `@__future` function is rejected.

module attributes {M.target_info = #M.target<triple="arm64-apple-macosx", arch="", features="", data_layout="", simd_bit_width=128>} {

kgen.func @regular_fn() -> !kgen.pointer<none> {
  // expected-error @+1 {{current_context()/await_future() may only be called inside a '@__future' async function}}
  %p = kgen.call @__future_ctx() : () -> !kgen.pointer<none>
  hlcf.return %p : !kgen.pointer<none>
}

}

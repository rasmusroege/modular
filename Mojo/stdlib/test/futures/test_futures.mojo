# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.futures import (
    BoxedTask,
    Context,
    Future,
    Poll,
    Waker,
    await_future,
    block_on,
    block_on_raising,
    current_context,
    future_yield,
)
from std.testing import assert_equal, assert_false, assert_true


struct MoveOnly(Movable):
    var val: Int64

    def __init__(out self, val: Int64):
        self.val = val


def test_poll_move_only() raises:
    var p1 = Poll[MoveOnly].pending()
    assert_true(p1.is_pending())
    assert_false(p1.is_ready())

    var p2 = Poll[MoveOnly].ready(MoveOnly(99))
    assert_true(p2.is_ready())
    var out = p2^.take()
    assert_equal(out.val, 99)


struct WakerCounts:
    var wakes: Int64
    var clones: Int64
    var drops: Int64

    def __init__(out self):
        self.wakes = 0
        self.clones = 0
        self.drops = 0


def _test_wake(data: UInt64):
    var ptr = MutPointer[WakerCounts, MutUntrackedOrigin](
        unsafe_from_address=Int(data)
    )
    ptr[].wakes += 1


def _test_clone(data: UInt64) -> UInt64:
    var ptr = MutPointer[WakerCounts, MutUntrackedOrigin](
        unsafe_from_address=Int(data)
    )
    ptr[].clones += 1
    return data


def _test_drop(data: UInt64):
    var ptr = MutPointer[WakerCounts, MutUntrackedOrigin](
        unsafe_from_address=Int(data)
    )
    ptr[].drops += 1


def test_waker_vtable_lifecycle() raises:
    var counts = WakerCounts()
    var addr = UInt64(Int(Pointer(to=counts)))
    var w1 = Waker(addr, _test_wake, _test_clone, _test_drop)
    var w2 = w1.copy()
    w1.wake()
    w2.wake()
    _ = w1^
    _ = w2^
    assert_equal(counts.wakes, 2)
    assert_equal(counts.clones, 1)
    assert_equal(counts.drops, 2)


struct DropCountingFuture(Future, Movable):
    comptime Output = Int64

    var remaining: Int
    var drops: MutPointer[Int64, MutUntrackedOrigin]

    def __init__(
        out self, remaining: Int, drops: MutPointer[Int64, MutUntrackedOrigin]
    ):
        self.remaining = remaining
        self.drops = drops

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        if self.remaining > 0:
            self.remaining -= 1
            ctx.waker().wake()
            return Poll[Int64].pending()
        return Poll[Int64].ready(1)

    def __deinit__(deinit self):
        self.drops[] += 1


struct PinnedSelfRef(Future, not Movable):
    comptime Output = Int64

    var step: Int
    var secret: Int64
    var self_ptr: UInt64
    var out_sink: MutPointer[Int64, MutUntrackedOrigin]

    def __init__(
        out self, secret: Int64, out_sink: MutPointer[Int64, MutUntrackedOrigin]
    ):
        self.step = 0
        self.secret = secret
        self.self_ptr = 0
        self.out_sink = out_sink

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        if self.step == 0:
            self.self_ptr = UInt64(Int(Pointer(to=self.secret)))
            self.step = 1
            return Poll[Int64].pending()
        var p = MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=Int(self.self_ptr)
        )
        var v = p[] * 3
        self.out_sink[] = v
        self.step = 2
        return Poll[Int64].ready(v)


def test_boxed_task_realloc_and_emplace() raises:
    var drops: Int64 = 0
    var drops_ptr = Pointer(to=drops).unsafe_origin_cast[MutUntrackedOrigin]()
    var pinned_out: Int64 = 0
    var pinned_ptr = Pointer(to=pinned_out).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var ctx = Context(Waker.noop())
    var tasks = List[BoxedTask]()
    # Push 32 tasks to force multiple List reallocations & BoxedTask moves.
    for i in range(32):
        tasks.append(BoxedTask.from_future(DropCountingFuture(i % 4, drops_ptr)))
    tasks.append(
        BoxedTask.emplace(
            lambda () -> PinnedSelfRef: PinnedSelfRef(14, pinned_ptr)
        )
    )

    # Poll half to completion, leave the rest Pending (mid-flight cancel!).
    for _ in range(2):
        for i in range(len(tasks)):
            if not tasks[i].is_done():
                _ = tasks[i].poll(ctx)

    # Destroy the entire list — all 32 DropCountingFutures must be dropped
    # exactly once (zero double-frees, zero leaks).
    _ = tasks^
    assert_equal(drops, 32)
    assert_equal(pinned_out, 42)


@__future
__async def zero_suspend_add(x: Int64) -> Int64:
    return x + 1


@__future
__async def inner_sum(n: Int64) -> Int64:
    var acc: Int64 = 0
    var i: Int64 = 1
    while i <= n:
        current_context()[].waker().wake()
        future_yield()
        acc += i
        i += 1
    return acc


@__future
__async def outer_sum(a: Int64, b: Int64) -> Int64:
    var x = __await inner_sum(a)
    var y = __await inner_sum(b)
    return x + y


def test_zero_suspend_and_nested_async() raises:
    # Zero-suspend @__future completes in a single poll.
    var f0 = zero_suspend_add(41)
    assert_equal(block_on(f0), 42)

    # Nested __await with live Waker propagation.
    var counts = WakerCounts()
    var ctx = Context(
        Waker(
            UInt64(Int(Pointer(to=counts))),
            _test_wake,
            _test_clone,
            _test_drop,
        )
    )
    var fut = outer_sum(3, 4)
    var result: Int64
    while True:
        var res = fut.poll(ctx)
        if res.is_ready():
            result = res^.take()
            break
    assert_equal(result, 16)
    assert_equal(counts.wakes, 7)


@__future
__async def cancel_inner(
    drops: MutPointer[Int64, MutUntrackedOrigin],
) -> Int64:
    return await_future(DropCountingFuture(2, drops))


@__future
__async def cancel_middle(
    drops: MutPointer[Int64, MutUntrackedOrigin],
) -> Int64:
    var a = __await cancel_inner(drops)
    var b = __await cancel_inner(drops)
    return a + b


@__future
__async def cancel_outer(
    drops: MutPointer[Int64, MutUntrackedOrigin],
) -> Int64:
    var m = __await cancel_middle(drops)
    var c = await_future(DropCountingFuture(2, drops))
    return m + c


def test_exhaustive_nested_cancellation() raises:
    """Exhaustively test mid-flight cancellation at EVERY poll count k in 0..7
    across a 3-level nested `@__future __async def` chain, verifying that every
    initialized child future is deterministically destroyed (zero leaks, zero
    double-drops).
    """
    var ctx = Context(Waker.noop())
    var expected_drops = [Int64(0), 1, 1, 2, 2, 3, 3, 3]
    for k in range(len(expected_drops)):
        var drops: Int64 = 0
        var drops_ptr = Pointer(to=drops).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var fut = cancel_outer(drops_ptr)
        var completed = False
        for _ in range(k):
            var res = fut.poll(ctx)
            if res.is_ready():
                completed = True
                assert_equal(res^.take(), 3)
                break
        # Drop `fut` right here (mid-flight for k < 7, post-complete for k == 7).
        _ = fut^
        assert_equal(drops, expected_drops[k])
        if k == 7:
            assert_true(completed)
        else:
            assert_false(completed)


struct DropGuard(Movable):
    """Ordinary Deinitable local resource (like a socket or buffer) held across
    suspension points inside a `@__future __async def`.
    """

    var val: Int64
    var drops: MutPointer[Int64, MutUntrackedOrigin]

    def __init__(
        out self, val: Int64, drops: MutPointer[Int64, MutUntrackedOrigin]
    ):
        self.val = val
        self.drops = drops

    def __deinit__(deinit self):
        self.drops[] += 1


@__future
__async def with_local_guards(
    drops: MutPointer[Int64, MutUntrackedOrigin],
) -> Int64:
    var g1 = DropGuard(10, drops)
    future_yield()  # state 1: only g1 is live
    var g2 = DropGuard(20, drops)
    future_yield()  # state 2: both g1 and g2 are live
    return g1.val + g2.val


def test_local_deinit_on_cancel() raises:
    """Exhaustively verify automatic per-state `__deinit__` of ordinary
    `Deinitable` locals at every poll count k in 0..3 (zero leaks, zero
    uninitialized drops, zero double-drops).
    """
    var ctx = Context(Waker.noop())
    var expected_drops = [Int64(0), 1, 2, 2]
    for k in range(len(expected_drops)):
        var drops: Int64 = 0
        var drops_ptr = Pointer(to=drops).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var fut = with_local_guards(drops_ptr)
        var completed = False
        for _ in range(k):
            var res = fut.poll(ctx)
            if res.is_ready():
                completed = True
                assert_equal(res^.take(), 30)
                break
        _ = fut^
        assert_equal(drops, expected_drops[k])
        if k == 3:
            assert_true(completed)
        else:
            assert_false(completed)


struct LifoGuard(Movable):
    """Records its `id` into `log_ptr[log_len[]]` when destroyed, proving
    strict reverse initialization (LIFO) drop order on cancellation.
    """

    var id: Int64
    var log_ptr: MutPointer[Int64, MutUntrackedOrigin]
    var log_len: MutPointer[Int64, MutUntrackedOrigin]

    def __init__(
        out self,
        id: Int64,
        log_ptr: MutPointer[Int64, MutUntrackedOrigin],
        log_len: MutPointer[Int64, MutUntrackedOrigin],
    ):
        self.id = id
        self.log_ptr = log_ptr
        self.log_len = log_len

    def __deinit__(deinit self):
        var idx = Int(self.log_len[])
        self.log_ptr.unsafe_offset(idx)[] = self.id
        self.log_len[] += 1


@__future
__async def with_conditional_and_loop_guards(
    cond: Bool,
    drops: MutPointer[Int64, MutUntrackedOrigin],
) -> Int64:
    if cond:
        var g_cond = DropGuard(100, drops)
        future_yield()
        _ = g_cond.val
    var i: Int64 = 0
    while i < 3:
        var g_loop = DropGuard(i, drops)
        future_yield()
        _ = g_loop.val
        i += 1
    return i


@__future
__async def with_lifo_guards(
    log_ptr: MutPointer[Int64, MutUntrackedOrigin],
    log_len: MutPointer[Int64, MutUntrackedOrigin],
) -> Int64:
    var g1 = LifoGuard(1, log_ptr, log_len)
    future_yield()
    var g2 = LifoGuard(2, log_ptr, log_len)
    future_yield()
    return g1.id + g2.id


def test_drop_flags_conditional_loop_and_lifo() raises:
    var ctx = Context(Waker.noop())

    # 1. Conditional init = False + loop re-init (3 loop suspends):
    #    k=0 -> 0 drops, k=1 -> 1, k=2 -> 2, k=3 -> 3, k=4 (done) -> 3
    var exp_false = [Int64(0), 1, 2, 3, 3]
    for k in range(len(exp_false)):
        var drops: Int64 = 0
        var dp = Pointer(to=drops).unsafe_origin_cast[MutUntrackedOrigin]()
        var fut = with_conditional_and_loop_guards(False, dp)
        for _ in range(k):
            var res = fut.poll(ctx)
            if res.is_ready():
                break
        _ = fut^
        assert_equal(drops, exp_false[k])

    # 2. Conditional init = True + loop re-init (1 cond + 3 loop suspends):
    #    k=0 -> 0, k=1 -> 1 (cond), k=2 -> 2, k=3 -> 3, k=4 -> 4, k=5 (done) -> 4
    var exp_true = [Int64(0), 1, 2, 3, 4, 4]
    for k in range(len(exp_true)):
        var drops: Int64 = 0
        var dp = Pointer(to=drops).unsafe_origin_cast[MutUntrackedOrigin]()
        var fut = with_conditional_and_loop_guards(True, dp)
        for _ in range(k):
            var res = fut.poll(ctx)
            if res.is_ready():
                break
        _ = fut^
        assert_equal(drops, exp_true[k])

    # 3. Strict LIFO drop order when cancelled in state 2 (both g1 & g2 live):
    #    g2 (id=2) MUST be dropped before g1 (id=1)!
    var log = [Int64(0), 0]
    var log_len: Int64 = 0
    var lp = log.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var llp = Pointer(to=log_len).unsafe_origin_cast[MutUntrackedOrigin]()
    var fut_lifo = with_lifo_guards(lp, llp)
    _ = fut_lifo.poll(ctx)  # state 1 (g1 live)
    _ = fut_lifo.poll(ctx)  # state 2 (g1 and g2 live)
    _ = fut_lifo^           # cancel in state 2 -> LIFO: [2, 1]
    assert_equal(log_len, 2)
    assert_equal(log[0], 2)
    assert_equal(log[1], 1)


@__future
__async def may_fail(
    x: Int64,
    fail: Bool,
    drops: MutPointer[Int64, MutUntrackedOrigin],
) raises -> Int64:
    var g = DropGuard(x, drops)
    future_yield()
    if fail:
        raise Error("boom")
    return g.val * 2


@__future
__async def raising_outer(
    x: Int64,
    fail: Bool,
    drops: MutPointer[Int64, MutUntrackedOrigin],
) raises -> Int64:
    var g_outer = DropGuard(1, drops)
    var v = __await may_fail(x, fail, drops)
    return v + g_outer.val


def test_raising_async_futures() raises:
    # 1. Happy path through nested raising @__future
    var drops_ok: Int64 = 0
    var dp_ok = Pointer(to=drops_ok).unsafe_origin_cast[MutUntrackedOrigin]()
    var f_ok = raising_outer(20, False, dp_ok)
    assert_equal(block_on_raising(f_ok), 41)
    _ = f_ok^
    assert_equal(drops_ok, 2)

    # 2. Raising path across suspend + nested __await: error propagates and
    #    both guards are dropped cleanly (no leaks, no double-drops).
    var drops_err: Int64 = 0
    var dp_err = Pointer(to=drops_err).unsafe_origin_cast[MutUntrackedOrigin]()
    var caught = False
    try:
        var f_err = raising_outer(20, True, dp_err)
        _ = block_on_raising(f_err)
    except e:
        caught = String(e) == "boom"
    assert_true(caught)
    assert_equal(drops_err, 2)

    # 3. Mid-flight cancellation of a raising nested future after poll 1:
    #    both outer and inner guards must be dropped via cascading _drop.
    var drops_cancel: Int64 = 0
    var dp_c = Pointer(to=drops_cancel).unsafe_origin_cast[MutUntrackedOrigin]()
    var ctx = Context(Waker.noop())
    var f_cancel = raising_outer(20, True, dp_c)
    var p1 = f_cancel.poll(ctx)
    assert_true(p1.is_pending())
    _ = f_cancel^
    assert_equal(drops_cancel, 2)


struct MovedReturnGuard(Movable):
    var drops: MutPointer[Int64, MutUntrackedOrigin]
    var val: Int64

    def __init__(
        out self, drops: MutPointer[Int64, MutUntrackedOrigin], val: Int64
    ):
        self.drops = drops
        self.val = val

    def __deinit__(deinit self):
        self.drops[] += 1


@__future
__async def return_moved_local_across_suspend(
    drops: MutPointer[Int64, MutUntrackedOrigin], take_early: Bool
) -> MovedReturnGuard:
    var g = MovedReturnGuard(drops, 99)
    future_yield()
    if take_early:
        return g^
    return MovedReturnGuard(drops, 100)


def test_return_moved_local_no_double_drop() raises:
    # 1. Early `return g^` across suspend: dropping the completed future must
    #    NOT double-drop `g` (only dropped once when caller drops `out`).
    var drops: Int64 = 0
    var dp = Pointer(to=drops).unsafe_origin_cast[MutUntrackedOrigin]()
    var fut = return_moved_local_across_suspend(dp, True)
    var out = block_on(fut)
    assert_equal(out.val, 99)
    _ = fut^
    assert_equal(drops, 0)
    _ = out^
    assert_equal(drops, 1)

    # 2. Mid-flight cancellation before `return g^`: `g` MUST still be dropped.
    var drops_cancel: Int64 = 0
    var dp_c = Pointer(to=drops_cancel).unsafe_origin_cast[MutUntrackedOrigin]()
    var ctx = Context(Waker.noop())
    var f_cancel = return_moved_local_across_suspend(dp_c, True)
    assert_true(f_cancel.poll(ctx).is_pending())
    _ = f_cancel^
    assert_equal(drops_cancel, 1)


@__future
__async def _owned_string_future(var s: String) -> Int64:
    future_yield()
    return Int64(s.byte_length())


@__future
__async def _await_owned_string() -> Int64:
    var s = String("hello-mojo")
    return __await _owned_string_future(s^)


@__future
__async def _owned_guard_future(var g: MovedReturnGuard) -> Int64:
    future_yield()
    return g.val


@__future
__async def _zero_suspend_owned_guard(var g: MovedReturnGuard) -> Int64:
    return g.val


def test_owned_var_arg_async_future() raises:
    # 1. Direct and nested __await with owned var String (both -O0 and -O2)
    var f1 = _await_owned_string()
    assert_equal(block_on(f1), 10)
    var f2 = _owned_string_future(String("world!"))
    assert_equal(block_on(f2), 6)

    # 2. Normal completion drops owned var Deinitable guard exactly once
    var drops_ok: Int64 = 0
    var dp_ok = Pointer(to=drops_ok).unsafe_origin_cast[MutUntrackedOrigin]()
    var f_ok = _owned_guard_future(MovedReturnGuard(dp_ok, 77))
    assert_equal(block_on(f_ok), 77)
    _ = f_ok^
    assert_equal(drops_ok, 1)

    # 3. Mid-flight cancellation drops owned var Deinitable guard via _drop
    var drops_cancel: Int64 = 0
    var dp_c = Pointer(to=drops_cancel).unsafe_origin_cast[MutUntrackedOrigin]()
    var ctx = Context(Waker.noop())
    var f_cancel = _owned_guard_future(MovedReturnGuard(dp_c, 88))
    assert_true(f_cancel.poll(ctx).is_pending())
    _ = f_cancel^
    assert_equal(drops_cancel, 1)

    # 4. Dropping a 0-suspend future BEFORE polling still drops owned var arg
    var drops_unpolled: Int64 = 0
    var dp_u = Pointer(to=drops_unpolled).unsafe_origin_cast[MutUntrackedOrigin]()
    var f_unpolled = _zero_suspend_owned_guard(MovedReturnGuard(dp_u, 99))
    _ = f_unpolled^
    assert_equal(drops_unpolled, 1)


def main() raises:
    test_poll_move_only()
    test_waker_vtable_lifecycle()
    test_boxed_task_realloc_and_emplace()
    test_zero_suspend_and_nested_async()
    test_exhaustive_nested_cancellation()
    test_local_deinit_on_cancel()
    test_drop_flags_conditional_loop_and_lifo()
    test_raising_async_futures()
    test_return_moved_local_no_double_drop()
    test_owned_var_arg_async_future()
    print("test_futures: ALL PASSED")

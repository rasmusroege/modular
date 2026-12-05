"""Slice 7 end-to-end test:
  3-level nested `__await` (`top` -> `middle` -> `inner_count`) PLUS awaiting a
  custom hand-written `Future` struct (`BonusFuture`) inside a `@__future
  __async def`, verifying live `Context` & `Waker` propagation through the
  entire nested async call stack at `-O2`.
"""

from std.futures import (
    BoxedTask,
    Context,
    Future,
    Poll,
    Waker,
    await_future,
    current_context,
    future_yield,
)


struct BonusFuture(Future, Movable):
    """Custom hand-written Future that suspends twice, waking the executor's
    Waker each time, before returning `amount`.
    """

    comptime Output = Int64

    var remaining: Int
    var amount: Int64

    def __init__(out self, amount: Int64):
        self.remaining = 2
        self.amount = amount

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        if self.remaining > 0:
            self.remaining -= 1
            ctx.waker().wake()
            return Poll[Int64].pending()
        return Poll[Int64].ready(self.amount)


@__future
__async def inner_count(n: Int64) -> Int64:
    var acc: Int64 = 0
    var i: Int64 = 1
    while i <= n:
        current_context()[].waker().wake()
        future_yield()
        acc += i
        i += 1
    return acc


@__future
__async def middle(a: Int64, b: Int64) -> Int64:
    var x = __await inner_count(a)
    var y = __await inner_count(b)
    return x + y


@__future
__async def top(a: Int64, b: Int64) -> Int64:
    var m = __await middle(a, b)
    var bonus = await_future(BonusFuture(100))
    return m + bonus


def _count_wake(data: UInt64):
    var ptr = MutPointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=Int(data)
    )
    ptr[] += 1


def main() raises:
    print("=== Slice 7: 3-Level Nested __await + Custom Future + Live Waker ===")

    var wake_count: Int64 = 0
    var waker = Waker(UInt64(Int(Pointer(to=wake_count))), _count_wake)
    var ctx = Context(waker^)

    # inner_count(3) = 6 (3 wakes) + inner_count(4) = 10 (4 wakes)
    # + BonusFuture(100) (2 wakes) = 116 total, 9 wakes, 10 polls!
    var fut = top(3, 4)
    var polls = 0
    var result: Int64
    while True:
        polls += 1
        var res = fut.poll(ctx)
        if res.is_ready():
            result = res^.take()
            break

    print(
        "top(3, 4): result =",
        result,
        "polls =",
        polls,
        "wakes =",
        wake_count,
    )
    if result != 116 or polls != 10 or wake_count != 9:
        raise Error("Nested __await check failed!")

    # Also run `top(2, 5)` inside a heterogeneous `BoxedTask`!
    var wake_count2: Int64 = 0
    var ctx2 = Context(
        Waker(UInt64(Int(Pointer(to=wake_count2))), _count_wake)
    )
    var task = BoxedTask.from_future(top(2, 5))
    var polls2 = 0
    while not task.is_done():
        polls2 += 1
        _ = task.poll(ctx2)
    print(
        "BoxedTask(top(2, 5)): polls =",
        polls2,
        "wakes =",
        wake_count2,
    )
    # 2 + 5 + 2 = 9 wakes, 10 polls!
    if polls2 != 10 or wake_count2 != 9:
        raise Error("BoxedTask nested __await check failed!")

    print("ALL SLICE 7 CHECKS PASSED!")

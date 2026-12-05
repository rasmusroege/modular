"""Slice 6 end-to-end test:
  100% pure single-file Mojo with `@__future __async def` returning
  `std.futures.AsyncFuture[T]` (conforming to `trait Future`), driven directly
  by `block_on` and `BoxedTask.from_future` with ZERO `@export`, ZERO dylibs,
  ZERO `OwnedDLHandle`, and ZERO manual `StateBuf`!
"""

from std.futures import (
    BoxedTask,
    Context,
    Future,
    Waker,
    block_on,
    future_yield,
)


@__future
__async def compute(x: Int64, flag: Bool) -> Int64:
    var a = x + 1
    future_yield()

    var b: Int64
    if flag:
        b = a + a
    else:
        b = a
    future_yield()

    # Loop across 3 more suspension points (+1 +2 +3 = +6)
    var i: Int64 = 1
    while i <= 3:
        future_yield()
        b += i
        i += 1

    return b


def main() raises:
    print("=== Slice 6: Native @__future __async def -> std.futures.AsyncFuture ===")

    # Case 1: Direct `block_on` on compiler-synthesized AsyncFuture[Int64]
    var f1 = compute(20, True)
    var r1 = block_on(f1)
    print("Case 1 (block_on compute(20, True)):  result =", r1)
    if r1 != 48:
        raise Error("Case 1 failed!")

    # Case 2: False branch
    var f2 = compute(20, False)
    var r2 = block_on(f2)
    print("Case 2 (block_on compute(20, False)): result =", r2)
    if r2 != 27:
        raise Error("Case 2 failed!")

    # Case 3: Pass `@__future` directly into heterogeneous `List[BoxedTask]`!
    var queue = List[BoxedTask]()
    queue.append(BoxedTask.from_future(compute(10, True)))
    queue.append(BoxedTask.from_future(compute(5, False)))
    var ctx = Context(Waker.noop())
    var rounds = 0
    while not (queue[0].is_done() and queue[1].is_done()):
        rounds += 1
        for i in range(len(queue)):
            if not queue[i].is_done():
                _ = queue[i].poll(ctx)
    print("Case 3 (BoxedTask queue of @__future tasks): done in", rounds, "rounds")
    if rounds != 6:
        raise Error("Case 3 failed!")

    # Case 4: Mid-flight cancellation — poll once (Pending), then drop via ASAP __deinit__!
    var f4 = compute(99, True)
    var p4 = f4.poll(ctx)
    print("Case 4 (mid-flight cancel): poll 1 is_ready =", p4.is_ready())
    if p4.is_ready():
        raise Error("Case 4 failed!")
    # f4 is automatically dropped here via AsyncFuture.__deinit__ -> compute_drop_vt!

    print("ALL SLICE 6 CHECKS PASSED!")

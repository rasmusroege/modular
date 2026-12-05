"""Slice 5 end-to-end test:
  Imports `Poll`, `Waker`, `Context`, `Future`, and `BoxedTask` directly from
  the compiled Mojo standard library (`std.futures` in `std.mojoc`) and runs
  three heterogeneous concrete futures in a single `List[BoxedTask]` queue:
    1. `CompilerComputeTask` (our -O2 compiler-generated `compute_future.mojo`)
    2. `PinnedSelfRefFuture` (`not Movable` self-referential future emplaced
       in-place via `BoxedTask.emplace` — address stability without `Pin`)
    3. `CancelTrackedTask` (cancelled mid-flight while Pending, verifying
       deterministic `F.__deinit__` execution via `BoxedTask.__deinit__`)
"""

from std.ffi import OwnedDLHandle
from std.futures import BoxedTask, Context, Future, Poll, Waker


struct StateBuf128(Copyable, Movable):
    var state: Int32
    var _pad: Int32
    var w1: Int64
    var w2: Int64
    var w3: Int64
    var w4: Int64
    var w5: Int64
    var w6: Int64
    var w7: Int64
    var w8: Int64
    var w9: Int64
    var w10: Int64
    var w11: Int64
    var w12: Int64
    var w13: Int64
    var w14: Int64
    var w15: Int64

    def __init__(out self):
        self.state = 0
        self._pad = 0
        self.w1 = 0
        self.w2 = 0
        self.w3 = 0
        self.w4 = 0
        self.w5 = 0
        self.w6 = 0
        self.w7 = 0
        self.w8 = 0
        self.w9 = 0
        self.w10 = 0
        self.w11 = 0
        self.w12 = 0
        self.w13 = 0
        self.w14 = 0
        self.w15 = 0


# 1. Concrete Future #1: wraps our -O2 compiler-generated state machine.
struct CompilerComputeTask(Future, Movable):
    comptime Output = Int64

    var st: StateBuf128
    var lib: OwnedDLHandle
    var result_sink: MutPointer[Int64, MutUntrackedOrigin]
    var initialized: Bool
    var x: Int64
    var flag: Bool

    def __init__(
        out self,
        x: Int64,
        flag: Bool,
        result_sink: MutPointer[Int64, MutUntrackedOrigin],
    ) raises:
        self.st = StateBuf128()
        self.lib = OwnedDLHandle("/tmp/slice4/libcompute_future.dylib")
        self.result_sink = result_sink
        self.initialized = False
        self.x = x
        self.flag = flag

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        if not self.initialized:
            self.lib.call["compute_init", NoneType](
                Pointer(to=self.st), self.x, self.flag, self.result_sink
            )
            self.initialized = True
        var ready = self.lib.call["compute_poll", UInt8](
            Pointer(to=self.st), Pointer(to=ctx)
        )
        if ready != 0:
            return Poll[Int64].ready(self.result_sink[])
        ctx.waker().wake()
        return Poll[Int64].pending()

    def __deinit__(deinit self):
        if self.initialized:
            self.lib.call["compute_drop", NoneType](Pointer(to=self.st))


# 2. Concrete Future #2: `not Movable` self-referential future!
#    Stores a raw pointer to its own `self.secret` field on poll 1 and
#    dereferences it on poll 2 — only sound because `BoxedTask.emplace`
#    constructs it directly on the heap and never moves it.
struct PinnedSelfRefFuture(Future, not Movable):
    comptime Output = Int64

    var step: Int
    var secret: Int64
    var self_ptr: UInt64
    var result_sink: MutPointer[Int64, MutUntrackedOrigin]

    def __init__(
        out self,
        secret: Int64,
        result_sink: MutPointer[Int64, MutUntrackedOrigin],
    ):
        self.step = 0
        self.secret = secret
        self.self_ptr = 0
        self.result_sink = result_sink

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        if self.step == 0:
            # Capture address of our own field across the suspension point!
            self.self_ptr = UInt64(Int(Pointer(to=self.secret)))
            self.step = 1
            ctx.waker().wake()
            return Poll[Int64].pending()
        # Dereference the self-referential pointer after resume.
        var p = MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=Int(self.self_ptr)
        )
        var val = p[] * 2
        self.result_sink[] = val
        self.step = 2
        return Poll[Int64].ready(val)


# 3. Concrete Future #3: always Pending, tracks deterministic `__deinit__` on cancel.
struct CancelTrackedTask(Future, Movable):
    comptime Output = Int64

    var drops_counter: MutPointer[Int64, MutUntrackedOrigin]

    def __init__(
        out self, drops_counter: MutPointer[Int64, MutUntrackedOrigin]
    ):
        self.drops_counter = drops_counter

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        return Poll[Int64].pending()

    def __deinit__(deinit self):
        self.drops_counter[] += 1


def _count_wake(data: UInt64):
    var ptr = MutPointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=Int(data)
    )
    ptr[] += 1


def main() raises:
    print("=== Slice 5: std.futures (Poll, Waker, Context, Future, BoxedTask) ===")

    var wake_count: Int64 = 0
    var compute_out: Int64 = 0
    var pinned_out: Int64 = 0
    var cancel_drops: Int64 = 0

    var waker = Waker(UInt64(Int(Pointer(to=wake_count))), _count_wake)
    var ctx = Context(waker^)

    # Heterogeneous task queue storing different concrete Future types!
    var queue = List[BoxedTask]()
    queue.append(
        BoxedTask.from_future(
            CompilerComputeTask(
                20,
                True,
                Pointer(to=compute_out).unsafe_origin_cast[MutUntrackedOrigin](),
            )
        )
    )
    var pinned_sink = Pointer(to=pinned_out).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    queue.append(
        BoxedTask.emplace(
            lambda () -> PinnedSelfRefFuture: PinnedSelfRefFuture(
                21, pinned_sink
            )
        )
    )

    # Round-robin poll both heterogeneous tasks to completion.
    var rounds = 0
    while not (queue[0].is_done() and queue[1].is_done()):
        rounds += 1
        for i in range(len(queue)):
            if not queue[i].is_done():
                _ = queue[i].poll(ctx)

    print(
        "Heterogeneous queue done in",
        rounds,
        "rounds: compute_out =",
        compute_out,
        "pinned_out =",
        pinned_out,
        "wakes =",
        wake_count,
    )
    if compute_out != 48 or pinned_out != 42 or wake_count != 6:
        raise Error("Heterogeneous queue check failed!")

    # Mid-flight cancellation: box CancelTrackedTask, poll once (Pending), then drop it.
    var cancel_task = BoxedTask.from_future(
        CancelTrackedTask(
            Pointer(to=cancel_drops).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    var still_ready = cancel_task.poll(ctx)
    print("Before cancel drop: ready =", still_ready, "drops =", cancel_drops)
    _ = cancel_task^
    print("After cancel drop:  drops =", cancel_drops)
    if still_ready or cancel_drops != 1:
        raise Error("Cancellation drop check failed!")

    print("ALL SLICE 5 CHECKS PASSED!")

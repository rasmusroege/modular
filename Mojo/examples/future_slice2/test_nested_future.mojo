"""Slice 2 end-to-end test:
  - Nested inline Future composition (`@outer_nested` embeds two `@inner_count`
    loop-across-suspend state machines inline — 104 bytes total, zero heap allocs).
  - Real macOS `kqueue` EVFILT_TIMER reactor driving the state machine.
  - Per-state cancellation (`@outer_nested_drop`) dropping only the active child.
"""

from std.ffi import OwnedDLHandle, c_int, external_call


struct Poll[T: Copyable & Deinitable](Copyable):
    var _ready: Bool
    var _value: Self.T

    def __init__(out self, *, ready: Bool, var value: Self.T):
        self._ready = ready
        self._value = value^

    @staticmethod
    def pending(var dummy: Self.T) -> Self:
        return Self(ready=False, value=dummy^)

    @staticmethod
    def ready(var value: Self.T) -> Self:
        return Self(ready=True, value=value^)

    def is_ready(self) -> Bool:
        return self._ready

    def unwrap(self) -> Self.T:
        return self._value.copy()


struct Context:
    var kq_fd: c_int

    def __init__(out self, kq_fd: c_int):
        self.kq_fd = kq_fd


trait Future:
    comptime Output: Copyable & Deinitable

    def poll(mut self, mut ctx: Context) -> Poll[Self.Output]:
        ...


comptime EVFILT_TIMER: Int16 = -7
comptime EV_ADD: UInt16 = 0x0001
comptime EV_ONESHOT: UInt16 = 0x0010


struct KEvent(Copyable, Movable):
    var ident: UInt64
    var filter: Int16
    var flags: UInt16
    var fflags: UInt32
    var data: Int64
    var udata: UInt64

    def __init__(
        out self,
        ident: UInt64 = 0,
        filter: Int16 = 0,
        flags: UInt16 = 0,
        fflags: UInt32 = 0,
        data: Int64 = 0,
        udata: UInt64 = 0,
    ):
        self.ident = ident
        self.filter = filter
        self.flags = flags
        self.fflags = fflags
        self.data = data
        self.udata = udata


def kqueue_open() -> c_int:
    return external_call["kqueue", c_int]()


def kqueue_close(fd: c_int):
    _ = external_call["close", c_int](fd)


def kqueue_arm_timer_ms(kq: c_int, timer_id: UInt64, ms: Int64):
    var kev = KEvent(
        ident=timer_id,
        filter=EVFILT_TIMER,
        flags=EV_ADD | EV_ONESHOT,
        fflags=0,
        data=ms,
        udata=timer_id,
    )
    var unused = KEvent()
    _ = external_call["kevent", c_int](
        kq, Pointer(to=kev), c_int(1), Pointer(to=unused), c_int(0), UInt64(0)
    )


def kqueue_wait_one(kq: c_int) -> UInt64:
    var unused = KEvent()
    var out_ev = KEvent()
    _ = external_call["kevent", c_int](
        kq, Pointer(to=unused), c_int(0), Pointer(to=out_ev), c_int(1), UInt64(0)
    )
    return out_ev.ident


# Exact layout of the compiler-generated inline state structs:
#   Inner = { i32 state, [4 x i8], i64 i, i64 acc, i64 n }   (32 bytes)
#   Outer = { i32 state, [4 x i8], Inner c1, i64 r1, Inner c2, i64 r2, i64 a, i64 b } (104 bytes)
struct InnerState(Copyable, Movable):
    var state: Int32
    var _pad: Int32
    var i: Int64
    var acc: Int64
    var n: Int64

    def __init__(out self):
        self.state = 99
        self._pad = 0
        self.i = 0
        self.acc = 0
        self.n = 0


struct OuterState(Copyable, Movable):
    var state: Int32
    var _pad: Int32
    var child1: InnerState
    var r1: Int64
    var child2: InnerState
    var r2: Int64
    var a: Int64
    var b: Int64

    def __init__(out self):
        self.state = 0
        self._pad = 0
        self.child1 = InnerState()
        self.r1 = 0
        self.child2 = InnerState()
        self.r2 = 0
        self.a = 0
        self.b = 0


struct NestedFuture(Future):
    comptime Output = Int64

    var state: OuterState
    var lib: OwnedDLHandle
    var polls: Int

    def __init__(out self, a: Int64, b: Int64) raises:
        self.state = OuterState()
        self.lib = OwnedDLHandle("/tmp/slice2/libnested_future.dylib")
        self.polls = 0
        self.lib.call["cabi_outer_init", NoneType](
            Pointer(to=self.state), a, b
        )
        # Sentinel to prove child2 is NOT touched when cancelled in state 1
        self.state.child2.state = 77

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        self.polls += 1
        var out_val: Int64 = 0
        var ready = self.lib.call["cabi_outer_poll", UInt8](
            Pointer(to=self.state),
            Pointer(to=ctx),
            Pointer(to=out_val),
        )
        if ready != 0:
            return Poll[Int64].ready(out_val)
        kqueue_arm_timer_ms(ctx.kq_fd, UInt64(self.polls), 5)
        return Poll[Int64].pending(0)

    def cancel(mut self):
        self.lib.call["cabi_outer_drop", NoneType](Pointer(to=self.state))


def block_on[F: Future](mut fut: F) -> F.Output:
    var kq = kqueue_open()
    var ctx = Context(kq)
    while True:
        var res = fut.poll(ctx)
        if res.is_ready():
            kqueue_close(kq)
            return res.unwrap()
        _ = kqueue_wait_one(kq)


def main() raises:
    print("=== Slice 2: Nested Inline Futures + Loop-Across-Suspend + Per-State Drop ===")

    # Case 1: Normal completion
    # inner_count(3) = 1+2+3 = 6 (3 suspends)
    # inner_count(4) = 1+2+3+4 = 10 (4 suspends)
    # outer_nested(3, 4) = 16 in 8 polls (0 heap allocations!)
    var f1 = NestedFuture(3, 4)
    var r1 = block_on(f1)
    print(
        "Case 1 (3, 4): result =",
        r1,
        "polls =",
        f1.polls,
        "outer.state =",
        f1.state.state,
        "child1.state =",
        f1.state.child1.state,
        "child2.state =",
        f1.state.child2.state,
    )
    if r1 != 16 or f1.polls != 8 or f1.state.state != 3:
        raise Error("Case 1 failed!")

    # Case 2: Cancel while suspended in state 1 (inside child1)
    # Must drop child1 (state -> 2) and NOT touch uninitialized child2 (sentinel stays 77)!
    var f2 = NestedFuture(3, 4)
    var kq = kqueue_open()
    var ctx = Context(kq)
    _ = f2.poll(ctx)
    _ = f2.poll(ctx)
    print(
        "Case 2 before drop: outer.state =",
        f2.state.state,
        "child1.state =",
        f2.state.child1.state,
        "child2.state =",
        f2.state.child2.state,
    )
    f2.cancel()
    print(
        "Case 2 after drop:  outer.state =",
        f2.state.state,
        "child1.state =",
        f2.state.child1.state,
        "child2.state =",
        f2.state.child2.state,
    )
    if f2.state.state != 3 or f2.state.child1.state != 2 or f2.state.child2.state != 77:
        raise Error("Case 2 failed!")

    # Case 3: Cancel while suspended in state 2 (child1 completed, inside child2)
    # Must drop child2 (state -> 2)!
    var f3 = NestedFuture(2, 5)
    _ = f3.poll(ctx)  # child1 suspend 1
    _ = f3.poll(ctx)  # child1 suspend 2
    _ = f3.poll(ctx)  # child1 done (2), child2 suspend 1
    print(
        "Case 3 before drop: outer.state =",
        f3.state.state,
        "child1.state =",
        f3.state.child1.state,
        "child2.state =",
        f3.state.child2.state,
    )
    f3.cancel()
    print(
        "Case 3 after drop:  outer.state =",
        f3.state.state,
        "child1.state =",
        f3.state.child1.state,
        "child2.state =",
        f3.state.child2.state,
    )
    kqueue_close(kq)
    if f3.state.state != 3 or f3.state.child2.state != 2:
        raise Error("Case 3 failed!")

    print("ALL SLICE 2 CHECKS PASSED!")

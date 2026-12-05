"""Slice 1 end-to-end test: Native Mojo Future trait + kqueue reactor driving
the compiler-generated state machine from `LowerFutureStateMachines`.
"""

from std.ffi import OwnedDLHandle, c_int, external_call


# ===----------------------------------------------------------------------=== #
# Future Protocol: Poll, Waker, Context, Future
# ===----------------------------------------------------------------------=== #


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


struct Waker(Copyable, Movable):
    """Type-erased waker carrying a raw data pointer and wake function."""

    var _data: UInt64
    var _wake_fn: def(UInt64) thin -> None

    def __init__(out self, data: UInt64, wake_fn: def(UInt64) thin -> None):
        self._data = data
        self._wake_fn = wake_fn

    def wake(self):
        self._wake_fn(self._data)


struct Context:
    var waker: Waker
    var kq_fd: c_int

    def __init__(out self, waker: Waker, kq_fd: c_int):
        self.waker = waker.copy()
        self.kq_fd = kq_fd


trait Future:
    comptime Output: Copyable & Deinitable

    def poll(mut self, mut ctx: Context) -> Poll[Self.Output]:
        ...


# ===----------------------------------------------------------------------=== #
# Minimal Single-Threaded macOS kqueue Reactor
# ===----------------------------------------------------------------------=== #

comptime EVFILT_TIMER: Int16 = -7
comptime EV_ADD: UInt16 = 0x0001
comptime EV_ONESHOT: UInt16 = 0x0010


struct KEvent(Copyable, Movable):
    """Exact 32-byte layout of macOS `struct kevent` on arm64."""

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
    var unused_ev = KEvent()
    var n = external_call["kevent", c_int](
        kq,
        Pointer(to=kev),
        c_int(1),
        Pointer(to=unused_ev),
        c_int(0),
        UInt64(0),
    )
    if n < 0:
        print("kevent arm failed:", n)


def kqueue_wait_one(kq: c_int) -> UInt64:
    var unused_ev = KEvent()
    var out_ev = KEvent()
    var n = external_call["kevent", c_int](
        kq,
        Pointer(to=unused_ev),
        c_int(0),
        Pointer(to=out_ev),
        c_int(1),
        UInt64(0),
    )
    if n <= 0:
        return 0
    return out_ev.ident


# ===----------------------------------------------------------------------=== #
# Compiler-Lowered State Machine Wrapper (`two_step` from LowerFutureStateMachines)
# ===----------------------------------------------------------------------=== #


struct TwoStepState(Copyable, Movable):
    """40-byte flat value-typed state struct matching `!llvm.struct<(i32, [4 x i8], i64, i64, i64, i1, [7 x i8])>`."""

    var state: Int32
    var _pad0: Int32
    var slot_a: Int64
    var slot_b: Int64
    var slot_x: Int64
    var slot_flag: UInt8
    var _pad1: UInt8
    var _pad2: UInt16
    var _pad3: UInt32

    def __init__(out self):
        self.state = 0
        self._pad0 = 0
        self.slot_a = 0
        self.slot_b = 0
        self.slot_x = 0
        self.slot_flag = 0
        self._pad1 = 0
        self._pad2 = 0
        self._pad3 = 0


struct CompilerLoweredTwoStep(Future):
    comptime Output = Int64

    var state: TwoStepState
    var lib: OwnedDLHandle
    var polls: Int

    def __init__(out self, x: Int64, flag: Bool) raises:
        self.state = TwoStepState()
        self.lib = OwnedDLHandle("/tmp/slice1/libtwo_step.dylib")
        self.polls = 0
        var flag_byte: UInt8 = 1 if flag else 0
        self.lib.call["cabi_two_step_init", NoneType](
            Pointer(to=self.state), x, Int64(999), flag_byte
        )

    def poll(mut self, mut ctx: Context) -> Poll[Int64]:
        self.polls += 1
        var out_val: Int64 = 0
        var ready = self.lib.call["cabi_two_step_poll", UInt8](
            Pointer(to=self.state),
            Pointer(to=ctx),
            Pointer(to=out_val),
        )
        if ready != 0:
            return Poll[Int64].ready(out_val)
        # Arm a real 15ms kqueue timer before yielding Pending.
        kqueue_arm_timer_ms(ctx.kq_fd, UInt64(self.polls), 15)
        return Poll[Int64].pending(0)

    def cancel(mut self):
        self.lib.call["cabi_two_step_drop", NoneType](
            Pointer(to=self.state)
        )


def _noop_wake(data: UInt64):
    pass


def block_on[F: Future](mut fut: F) -> F.Output:
    var kq = kqueue_open()
    var ctx = Context(Waker(0, _noop_wake), kq)
    while True:
        var res = fut.poll(ctx)
        if res.is_ready():
            kqueue_close(kq)
            return res.unwrap()
        _ = kqueue_wait_one(kq)


def main() raises:
    print("=== Slice 1: Compiler-Generated Future State Machine + kqueue ===")

    # Case 1: flag=True -> step1(20)=21 -> suspend -> step2(21,21)=42 -> suspend -> Ready(42)
    var f1 = CompilerLoweredTwoStep(20, True)
    var r1 = block_on(f1)
    print("Case 1 (x=20, flag=True):  result =", r1, "polls =", f1.polls, "final_state =", f1.state.state)
    if r1 != 42 or f1.polls != 3 or f1.state.state != 3:
        raise Error("Case 1 failed!")

    # Case 2: flag=False -> step1(20)=21 -> suspend -> else(21) -> suspend -> Ready(21)
    var f2 = CompilerLoweredTwoStep(20, False)
    var r2 = block_on(f2)
    print("Case 2 (x=20, flag=False): result =", r2, "polls =", f2.polls, "final_state =", f2.state.state)
    if r2 != 21 or f2.polls != 3 or f2.state.state != 3:
        raise Error("Case 2 failed!")

    # Case 3: Mid-flight cancellation after suspend 1
    var f3 = CompilerLoweredTwoStep(10, True)
    var kq = kqueue_open()
    var ctx = Context(Waker(0, _noop_wake), kq)
    var p = f3.poll(ctx)
    print("Case 3 (cancel after poll 1): is_ready =", p.is_ready(), "state_before_drop =", f3.state.state)
    f3.cancel()
    print("Case 3 (after drop): state_after_drop =", f3.state.state)
    kqueue_close(kq)
    if p.is_ready() or f3.state.state != 3:
        raise Error("Case 3 failed!")

    print("ALL SLICE 1 CHECKS PASSED!")

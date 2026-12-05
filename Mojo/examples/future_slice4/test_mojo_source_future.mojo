"""Slice 4 end-to-end test:
  Drives `compute_future.mojo` (100% pure Mojo source compiled directly by our
  forked `mojo-full build --emit shared-lib` with `-O2` into a zero-allocation
  Rust-style Future state machine) on a native macOS `kqueue` reactor!
"""

from std.ffi import OwnedDLHandle, c_int, external_call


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


def kqueue_tick(kq: c_int, id: UInt64):
    var kev = KEvent(
        ident=id, filter=EVFILT_TIMER, flags=EV_ADD | EV_ONESHOT, data=2, udata=id
    )
    var unused = KEvent()
    _ = external_call["kevent", c_int](
        kq, Pointer(to=kev), c_int(1), Pointer(to=unused), c_int(0), UInt64(0)
    )
    var out_ev = KEvent()
    _ = external_call["kevent", c_int](
        kq, Pointer(to=unused), c_int(0), Pointer(to=out_ev), c_int(1), UInt64(0)
    )


struct StateBuf128(Copyable, Movable):
    """Stack-allocated buffer holding the compiler-generated state machine (zero heap alloc!)."""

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


def run_compute_on_kqueue(
    ref lib: OwnedDLHandle, x: Int64, flag: Bool
) -> Tuple[Int64, Int, Int32]:
    var st = StateBuf128()
    var out_val: Int64 = 0
    lib.call["compute_init", NoneType](
        Pointer(to=st), x, flag, Pointer(to=out_val)
    )

    var kq = kqueue_open()
    var ctx: Int64 = 0
    var polls = 0
    while True:
        polls += 1
        var ready = lib.call["compute_poll", UInt8](
            Pointer(to=st), Pointer(to=ctx)
        )
        if ready != 0:
            break
        kqueue_tick(kq, UInt64(polls))
    kqueue_close(kq)
    return (out_val, polls, st.state)


def main() raises:
    print("=== Slice 4: Pure Mojo Source (-O2) -> Future State Machine + kqueue ===")
    var lib = OwnedDLHandle("/tmp/slice4/libcompute_future.dylib")

    # Case 1: x=20, flag=True -> a=21 -> b=42 -> +1+2+3 = 48 across 5 suspends (6 polls)
    var r1 = run_compute_on_kqueue(lib, 20, True)
    print("Case 1 (x=20, flag=True):  result =", r1[0], "polls =", r1[1], "final_state =", r1[2])
    if r1[0] != 48 or r1[1] != 6 or r1[2] != 4:
        raise Error("Case 1 failed!")

    # Case 2: x=20, flag=False -> a=21 -> b=21 -> +1+2+3 = 27 across 5 suspends (6 polls)
    var r2 = run_compute_on_kqueue(lib, 20, False)
    print("Case 2 (x=20, flag=False): result =", r2[0], "polls =", r2[1], "final_state =", r2[2])
    if r2[0] != 27 or r2[1] != 6 or r2[2] != 4:
        raise Error("Case 2 failed!")

    # Case 3: Mid-flight cancellation via compute_drop after poll 1
    var st3 = StateBuf128()
    var out3: Int64 = 0
    lib.call["compute_init", NoneType](
        Pointer(to=st3), Int64(10), True, Pointer(to=out3)
    )
    var ctx: Int64 = 0
    var ready = lib.call["compute_poll", UInt8](
        Pointer(to=st3), Pointer(to=ctx)
    )
    print("Case 3 before drop: ready =", ready, "state =", st3.state)
    lib.call["compute_drop", NoneType](Pointer(to=st3))
    print("Case 3 after drop:  state =", st3.state)
    if ready != 0 or st3.state != 4:
        raise Error("Case 3 failed!")

    print("ALL SLICE 4 CHECKS PASSED!")

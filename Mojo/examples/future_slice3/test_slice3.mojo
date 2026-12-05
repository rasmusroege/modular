"""Slice 3 end-to-end test:
  1. Compacted 72-byte nested future (child1 and child2 share the same slot;
     down from 104 bytes) + per-state cancellation on the shared slot.
  2. Heterogeneous `!pop.union` compaction (16B and 24B structs overlaid in 24B).
  3. `lit.try` / `except` / `lit.try.raise` spanning `co.suspend` (both happy
     path and raise-across-suspend -> suspend-in-except -> recover path).
"""

from std.ffi import OwnedDLHandle, c_int, external_call
from std.sys import size_of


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


struct CompactOuterState(Copyable, Movable):
    """72-byte compacted state struct (down from 104 bytes!)."""

    var state: Int32
    var _pad: Int32
    var child_state: Int32
    var _cpad: Int32
    var child_i: Int64
    var child_acc: Int64
    var child_n: Int64
    var r1: Int64
    var r2: Int64
    var a: Int64
    var b: Int64

    def __init__(out self):
        self.state = 0
        self._pad = 0
        self.child_state = 0
        self._cpad = 0
        self.child_i = 0
        self.child_acc = 0
        self.child_n = 0
        self.r1 = 0
        self.r2 = 0
        self.a = 0
        self.b = 0


struct RawBuf64(Copyable, Movable):
    """64-byte aligned buffer for heterogeneous union & try state structs."""

    var w0: Int64
    var w1: Int64
    var w2: Int64
    var w3: Int64
    var w4: Int64
    var w5: Int64
    var w6: Int64
    var w7: Int64

    def __init__(out self):
        self.w0 = 0
        self.w1 = 0
        self.w2 = 0
        self.w3 = 0
        self.w4 = 0
        self.w5 = 0
        self.w6 = 0
        self.w7 = 0


def main() raises:
    print("=== Slice 3: Slot Compaction (!pop.union) + Try/Except Across Suspend ===")
    var lib = OwnedDLHandle("/tmp/slice3/libslice3.dylib")
    var kq = kqueue_open()
    var ctx: Int64 = 0

    # 1. Compacted 72-byte nested future (child1 & child2 share the same 32-byte slot!)
    print("CompactOuterState size =", size_of[CompactOuterState](), "bytes (was 104 bytes)")
    var st = CompactOuterState()
    lib.call["cabi_outer72_init", NoneType](Pointer(to=st), Int64(3), Int64(4))
    var polls = 0
    var out_val: Int64 = 0
    while True:
        polls += 1
        var ready = lib.call["cabi_outer72_poll", UInt8](
            Pointer(to=st), Pointer(to=ctx), Pointer(to=out_val)
        )
        if ready != 0:
            break
        kqueue_tick(kq, UInt64(polls))
    print("Test 1 (compacted outer_nested(3, 4)): result =", out_val, "polls =", polls)
    if out_val != 16 or polls != 8 or size_of[CompactOuterState]() != 72:
        raise Error("Test 1 failed!")

    # 2. Heterogeneous !pop.union compaction (16B & 24B overlaid in 24B)
    var hbuf = RawBuf64()
    lib.call["cabi_hetero_init", NoneType](Pointer(to=hbuf), Int64(15), Int64(27))
    var hpolls = 0
    var hval: Int64 = 0
    while True:
        hpolls += 1
        var ready = lib.call["cabi_hetero_poll", UInt8](
            Pointer(to=hbuf), Pointer(to=ctx), Pointer(to=hval)
        )
        if ready != 0:
            break
        kqueue_tick(kq, UInt64(100 + hpolls))
    print("Test 2 (hetero !pop.union(15, 27)): result =", hval, "polls =", hpolls)
    if hval != 42 or hpolls != 3:
        raise Error("Test 2 failed!")

    # 3a. lit.try across suspend — happy path (should_fail = False) -> 2 polls, returns x = 7
    var tbuf1 = RawBuf64()
    lib.call["cabi_try_init", NoneType](Pointer(to=tbuf1), Int64(7), UInt8(0))
    var t1_polls = 0
    var t1_val: Int64 = 0
    while True:
        t1_polls += 1
        var ready = lib.call["cabi_try_poll", UInt8](
            Pointer(to=tbuf1), Pointer(to=ctx), Pointer(to=t1_val)
        )
        if ready != 0:
            break
        kqueue_tick(kq, UInt64(200 + t1_polls))
    print("Test 3a (try happy path, x=7): result =", t1_val, "polls =", t1_polls)
    if t1_val != 7 or t1_polls != 2:
        raise Error("Test 3a failed!")

    # 3b. lit.try across suspend — raising path (should_fail = True):
    #     poll 1: v = 7 + 10 = 17 -> suspend in try
    #     poll 2: raise(17) -> enters except(e=17) -> suspend in except
    #     poll 3: return 17 + 100 = 117
    var tbuf2 = RawBuf64()
    lib.call["cabi_try_init", NoneType](Pointer(to=tbuf2), Int64(7), UInt8(1))
    var t2_polls = 0
    var t2_val: Int64 = 0
    while True:
        t2_polls += 1
        var ready = lib.call["cabi_try_poll", UInt8](
            Pointer(to=tbuf2), Pointer(to=ctx), Pointer(to=t2_val)
        )
        if ready != 0:
            break
        kqueue_tick(kq, UInt64(300 + t2_polls))
    print("Test 3b (try raise->except across suspends, x=7): result =", t2_val, "polls =", t2_polls)
    if t2_val != 117 or t2_polls != 3:
        raise Error("Test 3b failed!")

    kqueue_close(kq)
    print("ALL SLICE 3 CHECKS PASSED!")

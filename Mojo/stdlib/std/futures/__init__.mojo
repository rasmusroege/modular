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
"""Core pull-based async primitives: `Poll`, `Waker`, `Context`, `Future`, and
type-erased `BoxedTask` for heterogeneous executor queues.
"""

from std.memory import MaybeUninit, OwnedPointer
from std.memory.alloc import Layout, alloc
from std.sys import size_of


# ===----------------------------------------------------------------------=== #
# future_yield
# ===----------------------------------------------------------------------=== #


@inline(.always)
def future_yield():
    """Suspend the current `@__future` async function once, yielding `Pending`
    to the driving executor.
    """
    __mlir_region suspend_body(hdl: __mlir_type.`!co.routine`):
        __mlir_op.`co.suspend.end`()
    __mlir_op.`co.suspend`[_region="suspend_body".value]()


@inline(.never)
def __future_ctx() -> __mlir_type.`!kgen.pointer<none>`:
    """Compiler intrinsic replaced by `LowerFutureStateMachines` with the live
    `Context` pointer passed to `_poll`.

    Returns:
        Opaque pointer to the active `Context` inside a `@__future` function.
    """
    var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=1)
    return __mlir_op.`pop.pointer.bitcast`[
        _type=__mlir_type.`!kgen.pointer<none>`
    ](p._get_kgen_pointer())


@inline(.always)
def current_context() -> MutPointer[Context, MutUntrackedOrigin]:
    """Return a mutable pointer to the active polling `Context` inside a
    `@__future` async function.

    Returns:
        Pointer to the current `Context` (and its `Waker`).
    """
    return {
        kgen_pointer = __mlir_op.`pop.pointer.bitcast`[
            _type=__mlir_type[`!kgen.pointer<`, Context, `>`]
        ](__future_ctx())
    }


@inline(.never)
def __future_run_deinit[T: Deinitable](ptr: MutPointer[T, MutUntrackedOrigin]):
    """Compiler-invoked per-state destructor trampoline used by
    `LowerFutureStateMachines` when a `@__future` task is cancelled mid-flight.

    Parameters:
        T: The `Deinitable` local or child future type to destroy.

    Args:
        ptr: Pointer to the initialized `T` slot inside the suspended frame.
    """
    ptr.unsafe_deinit_pointee()


comptime _CALLBACK_OFFSET: Int = 16


@inline(.never)
def __future_drop_async_future(slot: __mlir_type.`!kgen.pointer<none>`):
    """Non-generic drop trampoline for any `AsyncFuture[T, origins]` slot inside
    a suspended parent frame (reads the `!co.routine` handle stored at `slot`
    and invokes its vtable `drop_fn`, preserving LLVM pointer provenance).

    Args:
        slot: Pointer to the `AsyncFuture` field inside the parent state struct.
    """
    var hdl_ptr = MutPointer[
        MutPointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin
    ](
        kgen_pointer=__mlir_op.`pop.pointer.bitcast`[
            _type=__mlir_type[
                `!kgen.pointer<`, MutPointer[UInt8, MutUntrackedOrigin], `>`
            ]
        ](slot)
    )
    var base_u8 = hdl_ptr[]
    var vt = base_u8.unsafe_offset(_CALLBACK_OFFSET).unsafe_bitcast[
        _FutureVTable
    ]()
    vt[].drop_fn(base_u8.unsafe_origin_cast[MutAnyOrigin]())


@inline(.always)
def future_yield_with_drop[
    T: Deinitable
](ptr: MutPointer[T, MutUntrackedOrigin]):
    """Suspend the current `@__future` function and register `ptr` for
    automatic `__deinit__` if the task is dropped while suspended here.

    Parameters:
        T: The `Deinitable` type held at `ptr`.

    Args:
        ptr: Pointer to the live local or child future to destroy on cancel.
    """
    var drop_fn: def(MutPointer[T, MutUntrackedOrigin]) thin -> None = (
        __future_run_deinit[T]
    )
    __mlir_region suspend_body(hdl: __mlir_type.`!co.routine`):
        __mlir_op.`pop.external_call`[
            func="__future_drop_on_cancel".value, _type=NoneType
        ](
            __mlir_op.`pop.pointer.bitcast`[
                _type=__mlir_type.`!kgen.pointer<none>`
            ](ptr._get_kgen_pointer()),
            __mlir_op.`pop.pointer.bitcast`[
                _type=__mlir_type.`!kgen.pointer<none>`
            ](drop_fn),
        )
        __mlir_op.`co.suspend.end`()
    __mlir_op.`co.suspend`[_region="suspend_body".value]()
    _ = drop_fn


@inline(.always)
def await_future[F: Future & Movable](var fut: F) -> F.Output:
    """Await any concrete `Future` inside a `@__future __async def` function,
    forwarding the active `Context` and suspending whenever `fut.poll` returns
    `Pending`. If the enclosing task is cancelled while suspended, `fut` is
    deterministically destroyed.

    Parameters:
        F: Any concrete `Future` type.

    Args:
        fut: The future to drive to completion.

    Returns:
        The completed output value of `fut`.
    """
    while True:
        var ctx_p = current_context()
        var res = fut.poll(ctx_p[])
        if res.is_ready():
            return res^.take()
        future_yield_with_drop(
            Pointer(to=fut).unsafe_origin_cast[MutUntrackedOrigin]()
        )


# ===----------------------------------------------------------------------=== #
# Poll
# ===----------------------------------------------------------------------=== #


struct Poll[T: Movable & Deinitable](Movable):
    """Represents the result of polling a `Future`: either `Pending` or
    `Ready(value)`.

    Parameters:
        T: The output type produced when the future completes.
    """

    var _value: Optional[Self.T]

    def __init__(out self, *, var value: Optional[Self.T]):
        """Construct a `Poll` from an `Optional[T]`.

        Args:
            value: `Some(v)` for `Ready`, or `None` for `Pending`.
        """
        self._value = value^

    @staticmethod
    def pending() -> Self:
        """Construct a `Pending` poll result.

        Returns:
            A `Poll` indicating the future is not yet ready.
        """
        return Self(value=None)

    @staticmethod
    def ready(var value: Self.T) -> Self:
        """Construct a `Ready` poll result carrying `value`.

        Args:
            value: The completed output value.

        Returns:
            A `Poll` containing `value`.
        """
        return Self(value=Optional[Self.T](value^))

    def is_ready(self) -> Bool:
        """Return `True` if this poll result is `Ready`.

        Returns:
            `True` when a value is present, `False` when `Pending`.
        """
        return Bool(self._value)

    def is_pending(self) -> Bool:
        """Return `True` if this poll result is `Pending`.

        Returns:
            `True` when no value is present.
        """
        return not Bool(self._value)

    def take(deinit self) -> Self.T:
        """Consume a `Ready` poll result and move its inner value out.

        Returns:
            The owned output value.
        """
        return self._value.take()


# ===----------------------------------------------------------------------=== #
# Waker & Context
# ===----------------------------------------------------------------------=== #


def _noop_wake(data: UInt64):
    pass


def _noop_clone(data: UInt64) -> UInt64:
    return data


def _noop_drop(data: UInt64):
    pass


struct Waker(Copyable, Movable):
    """Type-erased handle used to notify an executor that a task can make
    progress.
    """

    comptime WakeFn = def(UInt64) thin -> None
    comptime CloneFn = def(UInt64) thin -> UInt64
    comptime DropFn = def(UInt64) thin -> None

    var _data: UInt64
    var _wake_fn: Self.WakeFn
    var _clone_fn: Self.CloneFn
    var _drop_fn: Self.DropFn

    def __init__(
        out self,
        data: UInt64,
        wake_fn: Self.WakeFn,
        clone_fn: Self.CloneFn = _noop_clone,
        drop_fn: Self.DropFn = _noop_drop,
    ):
        """Construct a `Waker` from an opaque data word and vtable functions.

        Args:
            data: Opaque executor-owned handle or pointer encoded as `UInt64`.
            wake_fn: Function called to schedule the task for polling.
            clone_fn: Function called when the `Waker` is copied.
            drop_fn: Function called when the `Waker` is destroyed.
        """
        self._data = data
        self._wake_fn = wake_fn
        self._clone_fn = clone_fn
        self._drop_fn = drop_fn

    def __init__(out self, *, copy: Self):
        """Clone this `Waker` via its vtable `clone_fn`.

        Args:
            copy: The `Waker` to clone.
        """
        self._data = copy._clone_fn(copy._data)
        self._wake_fn = copy._wake_fn
        self._clone_fn = copy._clone_fn
        self._drop_fn = copy._drop_fn

    def __deinit__(deinit self):
        """Release this `Waker` via its vtable `drop_fn`."""
        self._drop_fn(self._data)

    @staticmethod
    def noop() -> Self:
        """Create a no-op `Waker` useful for single-task `block_on` or tests.

        Returns:
            A `Waker` whose `wake()` does nothing.
        """
        return Self(0, _noop_wake, _noop_clone, _noop_drop)

    @inline(.always)
    def wake(self):
        """Notify the executor that the associated task should be polled."""
        self._wake_fn(self._data)


struct Context(Movable):
    """Execution context passed to `Future.poll`, carrying the task's `Waker`."""

    var _waker: Waker

    def __init__(out self, var waker: Waker):
        """Create a `Context` wrapping `waker`.

        Args:
            waker: The `Waker` for the currently polled task.
        """
        self._waker = waker^

    @inline(.always)
    def waker(ref self) -> ref [self._waker] Waker:
        """Return a reference to the task's `Waker`.

        Returns:
            An immutable reference to the underlying `Waker`.
        """
        return self._waker


# ===----------------------------------------------------------------------=== #
# Future Trait
# ===----------------------------------------------------------------------=== #


trait Future(Deinitable):
    """A value that represents an asynchronous computation driven by polling."""

    comptime Output: Movable & Deinitable

    def poll(mut self, mut ctx: Context) -> Poll[Self.Output]:
        """Attempt to resolve the future to its final value.

        Args:
            ctx: The polling `Context` providing the task's `Waker`.

        Returns:
            `Poll.ready(value)` if completed, or `Poll.pending()` if waiting.
        """
        ...


# ===----------------------------------------------------------------------=== #
# BoxedTask (Type-Erased `dyn Future` for Heterogeneous Executor Queues)
# ===----------------------------------------------------------------------=== #


def _poll_boxed_future[F: Future](raw: UInt64, mut ctx: Context) -> Bool:
    var ptr = MutPointer[F, MutUntrackedOrigin](unsafe_from_address=Int(raw))
    var res = ptr[].poll(ctx)
    return res.is_ready()


def _drop_boxed_future[F: Future](raw: UInt64):
    var ptr = MutPointer[F, MutUntrackedOrigin](unsafe_from_address=Int(raw))
    _ = OwnedPointer[F](unsafe_from_raw_pointer=ptr)


struct BoxedTask(Movable):
    """Type-erased, heap-pinned task owning any concrete `Future`.

    Once constructed, the inner `Future` is never moved in memory (providing
    address stability for self-referential state machines) and its destructor
    is guaranteed to run when the `BoxedTask` is dropped—including on
    mid-flight cancellation.
    """

    comptime PollFn = def(UInt64, mut Context) thin -> Bool
    comptime DropFn = def(UInt64) thin -> None

    var _data: UInt64
    var _poll_fn: Self.PollFn
    var _drop_fn: Self.DropFn
    var _done: Bool

    def __init__(
        out self,
        data: UInt64,
        poll_fn: Self.PollFn,
        drop_fn: Self.DropFn,
    ):
        """Internal constructor from raw address and vtable functions.

        Args:
            data: Heap address of the pinned future.
            poll_fn: Monomorphized poll trampoline.
            drop_fn: Monomorphized destroy+free trampoline.
        """
        self._data = data
        self._poll_fn = poll_fn
        self._drop_fn = drop_fn
        self._done = False

    def __deinit__(deinit self):
        """Destroy the inner `Future` (running its `__deinit__`) and free storage."""
        if self._data != 0:
            self._drop_fn(self._data)

    @staticmethod
    def from_future[F: Future & Movable](var fut: F) -> Self:
        """Box and pin `fut` on the heap behind a type-erased vtable.

        Parameters:
            F: Any concrete `Future` type.

        Args:
            fut: The future to take ownership of and pin on the heap.

        Returns:
            A `BoxedTask` suitable for storage in a heterogeneous task queue.
        """
        var mem = alloc(Layout[F].single())
        var ptr = mem^.unsafe_leak()
        ptr.unsafe_write(fut^)
        return Self(
            UInt64(Int(ptr)),
            _poll_boxed_future[F],
            _drop_boxed_future[F],
        )

    @staticmethod
    def emplace[F: Future](var init_with: Some[def() -> F]) -> Self:
        """Construct a potentially `not Movable` (self-referential/pinned)
        `Future` directly in-place on the heap behind a type-erased vtable.

        Parameters:
            F: Any concrete `Future` type (does not require `Movable`).

        Args:
            init_with: Factory constructing `F` directly into heap storage.

        Returns:
            A `BoxedTask` owning the pinned future.
        """
        var mem = alloc(Layout[F].single())
        var ptr = mem^.unsafe_leak()
        ptr.unsafe_write(init_with=init_with)
        return Self(
            UInt64(Int(ptr)),
            _poll_boxed_future[F],
            _drop_boxed_future[F],
        )

    def poll(mut self, mut ctx: Context) -> Bool:
        """Poll the underlying future once.

        Args:
            ctx: The polling `Context` carrying the task's `Waker`.

        Returns:
            `True` if the task completed, `False` if still pending.
        """
        if self._done:
            return True
        var ready = self._poll_fn(self._data, ctx)
        if ready:
            self._done = True
        return ready

    def is_done(self) -> Bool:
        """Return `True` if this task has already completed.

        Returns:
            `True` after `poll` has returned `True`.
        """
        return self._done


# ===----------------------------------------------------------------------=== #
# AsyncFuture (Compiler-Synthesized `@__future` Handle Conforming to `Future`)
# ===----------------------------------------------------------------------=== #


struct _FutureVTable(TrivialRegisterPassable):
    """16-byte vtable stored in the coroutine callback/closure slots of a
    `@__future` state machine handle (`poll_fn`, `drop_fn`).
    """

    # Use MutAnyOrigin so Mojo's exclusivity checker knows `poll_fn` may write
    # to caller stack slots (`out_slot`, `err_slot`) and never marks it `tail`.
    comptime RawPtr = MutPointer[UInt8, MutAnyOrigin]
    comptime PollVTableFn = def(Self.RawPtr, Self.RawPtr, Self.RawPtr) thin -> UInt8
    comptime DropVTableFn = def(Self.RawPtr) thin -> None

    var poll_fn: Self.PollVTableFn
    var drop_fn: Self.DropVTableFn


struct AsyncFuture[T: Movable & Deinitable, origins: OriginSet](
    Future, Movable
):
    """Compiler-backed `Future` returned by calling a `@__future __async def`
    function.

    Conforms to `std.futures.Future`, so it can be passed directly to
    `block_on`, `BoxedTask.from_future`, or any userland executor, and runs its
    per-state drop hook automatically when destroyed mid-flight.

    Parameters:
        T: The output type returned when the async function completes.
        origins: Captured origins of any borrowed arguments.
    """

    comptime Output = Self.T

    var _handle: __mlir_type.`!co.routine`

    @inline(.always)
    @implicit
    def __init__(out self, handle: __mlir_type.`!co.routine`):
        """Construct an `AsyncFuture` from a compiler-produced coroutine handle.

        Args:
            handle: The raw `!co.routine` handle.
        """
        self._handle = handle

    @inline(.always)
    def _vtable(self) -> Pointer[_FutureVTable, MutUntrackedOrigin]:
        comptime assert size_of[_FutureVTable]() == 16
        return {
            kgen_pointer = __mlir_op.`co.get_callback_ptr`[
                _type=__mlir_type[`!kgen.pointer<`, _FutureVTable, `>`]
            ](self._handle)
        }

    @inline(.always)
    def _base_ptr(self) -> _FutureVTable.RawPtr:
        """Compute the base pointer of the future state struct via negative GEP
        from the callback-slot vtable pointer, preserving LLVM pointer provenance.
        """
        var vt = self._vtable()
        return vt.unsafe_bitcast[UInt8]().unsafe_offset(
            -_CALLBACK_OFFSET
        ).unsafe_origin_cast[MutAnyOrigin]()

    def poll(mut self, mut ctx: Context) -> Poll[Self.T]:
        """Poll the compiler-generated state machine once.

        Args:
            ctx: The polling `Context` carrying the task's `Waker`.

        Returns:
            `Poll.ready(value)` if completed, or `Poll.pending()` if suspended.
        """
        var vt = self._vtable()
        var base = self._base_ptr()
        var ctx_p = Pointer(to=ctx).unsafe_bitcast[UInt8]().unsafe_origin_cast[
            MutAnyOrigin
        ]()
        var out_slot = MaybeUninit[Self.T]()
        var out_p = out_slot.unsafe_ptr().unsafe_bitcast[
            UInt8
        ]().unsafe_origin_cast[MutAnyOrigin]()
        var ready = vt[].poll_fn(base, ctx_p, out_p)
        if ready != 0:
            return Poll[Self.T].ready(out_slot^.unsafe_assume_init())
        out_slot^.unsafe_forget()
        return Poll[Self.T].pending()

    @inline(.always)
    def __await__(var self) -> Self.T:
        """Await this `AsyncFuture` inside another `@__future __async def`,
        forwarding the active `Context` and `Waker`. If the enclosing task is
        cancelled while suspended, this child future is deterministically
        destroyed.

        Returns:
            The completed output value of this future.
        """
        while True:
            var ctx_p = current_context()
            var res = self.poll(ctx_p[])
            if res.is_ready():
                return res^.take()
            var drop_fn: def(__mlir_type.`!kgen.pointer<none>`) thin -> None = (
                __future_drop_async_future
            )
            __mlir_region suspend_body(hdl: __mlir_type.`!co.routine`):
                __mlir_op.`pop.external_call`[
                    func="__future_drop_on_cancel".value, _type=NoneType
                ](
                    __mlir_op.`pop.pointer.bitcast`[
                        _type=__mlir_type.`!kgen.pointer<none>`
                    ](
                        __mlir_op.`lit.ref.to_pointer`(
                            __get_mvalue_as_litref(self)
                        )
                    ),
                    __mlir_op.`pop.pointer.bitcast`[
                        _type=__mlir_type.`!kgen.pointer<none>`
                    ](drop_fn),
                )
                __mlir_op.`co.suspend.end`()
            __mlir_op.`co.suspend`[_region="suspend_body".value]()
            _ = drop_fn

    def __deinit__(deinit self):
        """Drop the state machine (running per-state cleanup) and free storage."""
        var vt = self._vtable()
        vt[].drop_fn(self._base_ptr())


def block_on[F: Future](mut fut: F) -> F.Output:
    """Drive `fut` to completion on the current thread using a no-op `Waker`.

    Parameters:
        F: Any concrete `Future` type.

    Args:
        fut: The future to poll until `Poll.ready`.

    Returns:
        The completed output value of `fut`.
    """
    var ctx = Context(Waker.noop())
    while True:
        var res = fut.poll(ctx)
        if res.is_ready():
            return res^.take()


# ===----------------------------------------------------------------------=== #
# RaisingAsyncFuture (Compiler-Synthesized `@__future ... raises` Handle)
# ===----------------------------------------------------------------------=== #


struct _RaisingFutureVTable(TrivialRegisterPassable):
    """16-byte vtable for raising `@__future` state machines.

    `poll_fn` returns:
      - `0`: `Pending`
      - `1`: `Ready` (output written to `out_val`)
      - `2`: `Raised` (error written to `out_err`)
    """

    comptime RawPtr = MutPointer[UInt8, MutAnyOrigin]
    comptime PollVTableFn = def(
        Self.RawPtr, Self.RawPtr, Self.RawPtr, Self.RawPtr
    ) thin -> UInt8
    comptime DropVTableFn = def(Self.RawPtr) thin -> None

    var poll_fn: Self.PollVTableFn
    var drop_fn: Self.DropVTableFn


struct RaisingAsyncFuture[T: Movable & Deinitable, origins: OriginSet](Movable):
    """Compiler-backed fallible future returned by calling a
    `@__future __async def ... raises -> T` function.

    Parameters:
        T: The output type returned when the async function succeeds.
        origins: Captured origins of any borrowed arguments.
    """

    var _handle: __mlir_type.`!co.routine`

    @inline(.always)
    @implicit
    def __init__(out self, handle: __mlir_type.`!co.routine`):
        """Construct a `RaisingAsyncFuture` from a compiler-produced handle.

        Args:
            handle: The raw `!co.routine` handle.
        """
        self._handle = handle

    @inline(.always)
    def _vtable(self) -> Pointer[_RaisingFutureVTable, MutUntrackedOrigin]:
        comptime assert size_of[_RaisingFutureVTable]() == 16
        return {
            kgen_pointer = __mlir_op.`co.get_callback_ptr`[
                _type=__mlir_type[`!kgen.pointer<`, _RaisingFutureVTable, `>`]
            ](self._handle)
        }

    @inline(.always)
    def _base_ptr(self) -> _RaisingFutureVTable.RawPtr:
        var vt = self._vtable()
        return vt.unsafe_bitcast[UInt8]().unsafe_offset(
            -_CALLBACK_OFFSET
        ).unsafe_origin_cast[MutAnyOrigin]()

    def poll(mut self, mut ctx: Context) raises -> Poll[Self.T]:
        """Poll the raising state machine once.

        Args:
            ctx: The polling `Context` carrying the task's `Waker`.

        Returns:
            `Poll.ready(value)` if completed, or `Poll.pending()` if suspended.

        Raises:
            If the async function raised an `Error`.
        """
        var vt = self._vtable()
        var base = self._base_ptr()
        var ctx_p = Pointer(to=ctx).unsafe_bitcast[UInt8]().unsafe_origin_cast[
            MutAnyOrigin
        ]()
        var out_slot = MaybeUninit[Self.T]()
        var err_slot = MaybeUninit[Error]()
        var out_p = out_slot.unsafe_ptr().unsafe_bitcast[
            UInt8
        ]().unsafe_origin_cast[MutAnyOrigin]()
        var err_p = err_slot.unsafe_ptr().unsafe_bitcast[
            UInt8
        ]().unsafe_origin_cast[MutAnyOrigin]()
        var status = vt[].poll_fn(base, ctx_p, out_p, err_p)
        if status == 1:
            err_slot^.unsafe_forget()
            return Poll[Self.T].ready(out_slot^.unsafe_assume_init())
        if status == 2:
            out_slot^.unsafe_forget()
            raise err_slot^.unsafe_assume_init()
        out_slot^.unsafe_forget()
        err_slot^.unsafe_forget()
        return Poll[Self.T].pending()

    @inline(.always)
    def __await__(var self) raises -> Self.T:
        """Await this `RaisingAsyncFuture` inside another `@__future __async def
        ... raises`, forwarding `Context`, propagating errors, and dropping on
        mid-flight cancellation.

        Returns:
            The completed output value of this future.

        Raises:
            If this future raises an `Error`.
        """
        while True:
            var ctx_p = current_context()
            var res = self.poll(ctx_p[])
            if res.is_ready():
                return res^.take()
            var drop_fn: def(__mlir_type.`!kgen.pointer<none>`) thin -> None = (
                __future_drop_async_future
            )
            __mlir_region suspend_body(hdl: __mlir_type.`!co.routine`):
                __mlir_op.`pop.external_call`[
                    func="__future_drop_on_cancel".value, _type=NoneType
                ](
                    __mlir_op.`pop.pointer.bitcast`[
                        _type=__mlir_type.`!kgen.pointer<none>`
                    ](
                        __mlir_op.`lit.ref.to_pointer`(
                            __get_mvalue_as_litref(self)
                        )
                    ),
                    __mlir_op.`pop.pointer.bitcast`[
                        _type=__mlir_type.`!kgen.pointer<none>`
                    ](drop_fn),
                )
                __mlir_op.`co.suspend.end`()
            __mlir_op.`co.suspend`[_region="suspend_body".value]()
            _ = drop_fn

    def __deinit__(deinit self):
        """Drop the state machine (running per-state cleanup) and free storage."""
        var vt = self._vtable()
        vt[].drop_fn(self._base_ptr())


def block_on_raising[
    T: Movable & Deinitable, origins: OriginSet
](mut fut: RaisingAsyncFuture[T, origins]) raises -> T:
    """Drive a `RaisingAsyncFuture` to completion on the current thread.

    Parameters:
        T: The output type of `fut`.
        origins: Captured origins of `fut`.

    Args:
        fut: The raising future to poll until completion or error.

    Returns:
        The completed output value of `fut`.

    Raises:
        If `fut` raises an `Error`.
    """
    var ctx = Context(Waker.noop())
    while True:
        var res = fut.poll(ctx)
        if res.is_ready():
            return res^.take()

"""Pure Mojo source compiled directly to a shared library by our forked `mojo`
compiler — `LowerFutureStateMachines` lowers `compute` automatically into
zero-allocation `compute_init_into`, `compute_poll_into`, `compute_drop_into`!
"""


@inline(.always)
def _future_yield():
    __mlir_region suspend_body(hdl: __mlir_type.`!co.routine`):
        __mlir_op.`co.suspend.end`()
    __mlir_op.`co.suspend`[_region="suspend_body".value]()


@export("compute")
@__llvm_metadata(`future_sm`=__mlir_attr.`unit`)
__async def compute(x: Int64, flag: Bool) abi("C") -> Int64:
    var a = x + 1
    _future_yield()

    var b: Int64
    if flag:
        b = a + a
    else:
        b = a
    _future_yield()

    # Loop across suspension points: add 1..3 across 3 more suspends (+6)
    var i: Int64 = 1
    while i <= 3:
        _future_yield()
        b += i
        i += 1

    return b

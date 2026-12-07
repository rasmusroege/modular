//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Slice 1 prototype: Rust-style pull-based Future state machine lowering.
//
// Transforms any `kgen.func @foo(args...) async -> T attributes {future_sm}`
// into:
//   1. A flat, value-typed state struct:
//        !State = !kgen.struct<(i32, <live_across_suspend_locals...>)>
//      (field 0 is the state discriminant: 0 = Unpolled, 1..N = suspended at
//      suspend i, N+1 = Done/Dropped; zero heap allocation, zero callback/
//      closure/resume header fields).
//   2. `@foo_init(args...) -> !State` — constructs the initial state by value.
//   3. `@foo_poll(%self: !kgen.pointer<!State>, %ctx: !kgen.pointer<none>)
//        -> !kgen.struct<(i1, T)>` — pull-based poll() returning Poll[T]
//      ({0, undef} = Pending, {1, val} = Ready), tagged with `coroutineType`
//      and `futurePoll` so LowerSuspensionPoints emits the `llvm.switch` on
//      field 0 with a poll-after-done trap and no push callbacks.
//   4. `@foo_drop(%self: !kgen.pointer<!State>)` — cancellation hook that
//      transitions the state machine to Done.
//===----------------------------------------------------------------------===//

#include "FrameData.h"
#include "FrameEvaluation.h"
#include "Mojo/CODialect/CODialect.h"
#include "Mojo/CODialect/COOps.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/POPDialect/POPDialect.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/ToolCommon/KGENPasses.h"
#include "Mojo/TransformUtils/AsyncUtils.h"
#include "mlir/Analysis/SymbolTableAnalysis.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/Pass.h"

using namespace M;
using namespace KGEN;
using M::HLCF::ReturnOp;
using namespace POP;
using namespace CO;

namespace M::KGEN {
#define GEN_PASS_DEF_LOWERFUTURESTATEMACHINES
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {

/// Field 0 is always `state: i32`.
constexpr unsigned kFutureStateField = 0;

struct LowerFutureStateMachinesPass
    : impl::LowerFutureStateMachinesBase<LowerFutureStateMachinesPass> {
  using LowerFutureStateMachinesBase::LowerFutureStateMachinesBase;
  void runOnOperation() override;
};

static unsigned numberSuspends(FuncOp funcOp) {
  unsigned nextState = 0;
  funcOp.walk([&](SuspendOp suspend) {
    suspend.setState(static_cast<uint32_t>(++nextState));
  });
  return nextState;
}

static FuncOp createFuncInSymtab(mlir::SymbolTable &symtab, FuncOp insertBefore,
                                 Location loc, StringAttr name, FuncType sig) {
  OpBuilder detached(loc.getContext());
  auto fn = FuncOp::create(detached, loc, name, sig);
  symtab.insert(fn, insertBefore->getIterator());
  return fn;
}

static LogicalResult lowerFutureFunction(FuncOp original,
                                         mlir::SymbolTable &symtab,
                                         mlir::DominanceInfo &domInfo,
                                         TargetInfoAttr targetInfo,
                                         ArrayRef<InvokeOp> invokeCallers) {
  auto *ctx = original.getContext();
  ImplicitLocOpBuilder b(original.getLoc(), ctx);

  bool isThrowing = original.isThrows();

  // Number all suspension points before frame liveness analysis.
  unsigned numSuspends = numberSuspends(original);
  unsigned doneState = numSuspends + 1;

  // Detect optional ByRefResult / ByRefError arguments and OwnedMem (`var`) args.
  // Also detect pointer arguments destroyed by `::__deinit__`/`::__del__` inside
  // `original` (e.g. after `LowerClosures` wraps an owned arg into an async
  // closure with an ImmMem/Ref convention).
  int byRefResultArgIdx = -1;
  int byRefErrorArgIdx = -1;
  DenseMap<unsigned, Type> ownedMemArgPointeeTy;
  {
    auto sig = original.getFuncTypeGenerator().getBody();
    for (auto [i, conv] : llvm::enumerate(sig.getArgConventions())) {
      if (conv == ArgConvention::ByRefResult)
        byRefResultArgIdx = static_cast<int>(i);
      else if (conv == ArgConvention::ByRefError)
        byRefErrorArgIdx = static_cast<int>(i);
      else if (conv == ArgConvention::OwnedMem ||
               conv == ArgConvention::DeinitMem) {
        if (i < original.getNumArguments()) {
          if (auto ptrTy = dyn_cast<PointerType>(
                  original.getArgument(i).getType())) {
            ownedMemArgPointeeTy[static_cast<unsigned>(i)] =
                ptrTy.getElementType();
          }
        }
      }
    }
    auto traceToArg = [&](Value v) -> std::optional<unsigned> {
      SmallPtrSet<Operation *, 8> visited;
      while (Operation *def = v.getDefiningOp()) {
        if (!visited.insert(def).second)
          break;
        if (auto bc = dyn_cast<PointerBitcastOp>(def))
          v = bc.getInput();
        else
          break;
      }
      if (auto ba = dyn_cast<BlockArgument>(v)) {
        if (ba.getOwner() == original.getBody())
          return ba.getArgNumber();
      }
      return std::nullopt;
    };
    original.walk([&](CallOp call) {
      if (call.getNumOperands() != 1)
        return;
      auto sym = call.getCalleeSymbol();
      if (!sym)
        return;
      StringRef name = sym.getLeafReference().getValue();
      if (!name.contains("::__deinit__") && !name.contains("::__del__"))
        return;
      Value argVal = call.getOperand(0);
      auto argIdxOpt = traceToArg(argVal);
      if (!argIdxOpt) {
        if (auto ld = argVal.getDefiningOp<LoadOp>())
          argIdxOpt = traceToArg(ld.getOperand());
      }
      if (!argIdxOpt)
        return;
      unsigned idx = *argIdxOpt;
      if (static_cast<int>(idx) == byRefResultArgIdx ||
          static_cast<int>(idx) == byRefErrorArgIdx)
        return;
      if (auto ptrTy = dyn_cast<PointerType>(original.getArgument(idx).getType()))
        ownedMemArgPointeeTy[idx] = ptrTy.getElementType();
    });
  }

  // Reuse Mojo's liveness-based frame evaluator (cold: include live args).
  auto rematerialize = [&](FuncOp func, FrameInterface &frame) {
    cloneFrameArgs(func, b, domInfo, frame);
  };
  FrameData frameData(original, /*errorValue=*/Value(),
                      /*resultValue=*/Value(), rematerialize,
                      /*isHot=*/false, evaluateFrameByLiveness);

  // Ensure every used argument (including in 0-suspend futures where no value
  // crosses a suspend) has a frame slot so `_poll` can reload it after
  // erasing original arguments.
  DenseSet<int> argsAlreadyInFrame;
  for (auto [argIdx, frameSlot] : frameData.argsInFrame)
    argsAlreadyInFrame.insert(argIdx);
  for (unsigned i = 0; i < original.getNumArguments(); ++i) {
    Value arg = original.getArgument(i);
    if (arg.use_empty() || argsAlreadyInFrame.contains(static_cast<int>(i)))
      continue;
    unsigned newSlot = static_cast<unsigned>(frameData.frameTypes.size());
    frameData.frameTypes.push_back(arg.getType());
    frameData.argsInFrame.emplace_back(static_cast<int>(i),
                                       static_cast<int>(newSlot));
  }

  // -------------------------------------------------------------------------
  // Slot compaction: compute conservative live intervals for promoted
  // `pop.stack_allocation` ops and overlay non-overlapping allocations into
  // shared slots (using `!pop.union` when overlaid types differ, or direct
  // slot sharing when types match).
  // -------------------------------------------------------------------------
  DenseMap<Operation *, std::pair<unsigned, unsigned>> opSpan;
  unsigned nextOpIdx = 0;
  std::function<void(Operation *)> assignSpans = [&](Operation *op) {
    unsigned start = nextOpIdx++;
    for (Region &r : op->getRegions())
      for (Block &blk : r)
        for (Operation &child : blk)
          assignSpans(&child);
    unsigned end = nextOpIdx++;
    opSpan[op] = {start, end};
  };
  assignSpans(original);

  DenseMap<unsigned, StackAllocationOp> slotToAlloc;
  DenseSet<Operation *> promotedAllocOps;
  original.walk([&](StackAllocationOp alloc) {
    auto it = frameData.valueToIndexInFrame.find(alloc.getResult());
    if (it != frameData.valueToIndexInFrame.end()) {
      slotToAlloc[it->second] = alloc;
      promotedAllocOps.insert(alloc.getOperation());
    }
  });

  // Self-referential borrow detection (address-stability / pinning check):
  // If any pointer value live across a suspend (either directly in the frame
  // or stored into a promoted local) derives from a promoted StackAllocationOp
  // in this same future, moving the future in memory would invalidate it.
  auto isDerivedFromPromotedAlloc = [&](Value v) -> bool {
    SmallPtrSet<Operation *, 8> visited;
    while (Operation *def = v.getDefiningOp()) {
      if (!visited.insert(def).second)
        return false;
      if (promotedAllocOps.contains(def))
        return true;
      if (auto gep = dyn_cast<StructGEPOp>(def)) {
        v = gep.getContainer();
      } else if (auto bc = dyn_cast<PointerBitcastOp>(def)) {
        v = bc.getInput();
      } else {
        return false;
      }
    }
    return false;
  };

  bool isSelfReferential = false;
  for (auto &[val, slot] : frameData.valueToIndexInFrame) {
    if (slotToAlloc.contains(slot))
      continue;
    if (isa<PointerType>(val.getType()) && isDerivedFromPromotedAlloc(val)) {
      isSelfReferential = true;
      break;
    }
  }
  if (!isSelfReferential) {
    original.walk([&](StoreOp store) {
      Value stored = store.getOperand(0);
      Value dest = store.getOperand(1);
      if (isa<PointerType>(stored.getType()) &&
          isDerivedFromPromotedAlloc(stored) &&
          isDerivedFromPromotedAlloc(dest)) {
        isSelfReferential = true;
      }
    });
  }

  struct CompactBucket {
    SmallVector<std::pair<unsigned, unsigned>> intervals;
    SmallVector<Type> memberTypes;
    unsigned fieldIdx = 0;
  };
  SmallVector<CompactBucket> allocBuckets;
  SmallVector<unsigned> rawSlotToField(frameData.frameTypes.size(), 0);
  SmallVector<bool> fieldIsUnion;

  bool hasInvokeCallers = !invokeCallers.empty();

  // Build compacted state struct:
  //   - Field 0 is always `state: i32`.
  //   - When called via `co.invoke` (returning `std.futures.AsyncFuture`), reserve
  //     fields 1..3 matching `AsyncContinuationField` offsets so
  //     `co.get_callback_ptr` points straight to `{poll_vtable_fn, drop_vtable_fn}`
  //     at fields 2 and 3 (offsets 16 and 24).
  SmallVector<Type> stateFields;
  stateFields.push_back(b.getI32Type());
  fieldIsUnion.push_back(false);
  auto opaquePtrTy = PointerType::get(KGEN::NoneType::get(ctx));
  if (hasInvokeCallers) {
    stateFields.push_back(opaquePtrTy); // field 1: reserved (offset 8)
    fieldIsUnion.push_back(false);
    stateFields.push_back(opaquePtrTy); // field 2: poll_vtable_fn (offset 16)
    fieldIsUnion.push_back(false);
    stateFields.push_back(opaquePtrTy); // field 3: drop_vtable_fn (offset 24)
    fieldIsUnion.push_back(false);
  }

  // Escape check: only compact a StackAllocationOp if its address never
  // escapes into a stored pointer or arbitrary call that could retain it
  // beyond its lexical user span.
  auto allocEscapes = [&](StackAllocationOp alloc) -> bool {
    SmallVector<Value> worklist{alloc.getResult()};
    SmallPtrSet<Value, 8> seen;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (isa<LoadOp, StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(
                user))
          continue;
        if (auto store = dyn_cast<StoreOp>(user)) {
          // Safe only when `v` is the destination address (operand 1), not the
          // value being stored (operand 0).
          if (use.getOperandNumber() == 1)
            continue;
          return true;
        }
        if (auto gep = dyn_cast<StructGEPOp>(user)) {
          worklist.push_back(gep.getResult());
          continue;
        }
        if (auto bc = dyn_cast<PointerBitcastOp>(user)) {
          worklist.push_back(bc.getResult());
          continue;
        }
        if (auto call = dyn_cast<CallOp>(user)) {
          if (auto sym = call.getCalleeSymbol()) {
            StringRef name = sym.getLeafReference().getValue();
            // Known non-escaping child future poll/drop markers.
            if (name == "__future_drop_target" ||
                name.contains("__future_drop_on_cancel") ||
                name.contains("::__deinit__") || name.contains("::__del__") ||
                name.ends_with("_poll") || name.ends_with("_drop"))
              continue;
          }
          return true;
        }
        if (auto extCall = dyn_cast<ExternalCallOp>(user)) {
          if (extCall.getCallee().getValue() == "__future_drop_on_cancel")
            continue;
          return true;
        }
        return true;
      }
    }
    return false;
  };

  // Color promoted StackAllocationOps by non-overlapping live intervals.
  for (unsigned rawSlot = 0; rawSlot < frameData.frameTypes.size(); ++rawSlot) {
    auto allocIt = slotToAlloc.find(rawSlot);
    if (allocIt == slotToAlloc.end())
      continue;
    StackAllocationOp alloc = allocIt->second;
    Type elemTy = frameData.frameTypes[rawSlot];

    // Escaping allocations get their own dedicated, never-overlaid field.
    if (allocEscapes(alloc)) {
      rawSlotToField[rawSlot] = static_cast<unsigned>(stateFields.size());
      stateFields.push_back(elemTy);
      fieldIsUnion.push_back(false);
      continue;
    }

    unsigned lo = UINT_MAX, hi = 0;
    for (Operation *user : alloc.getResult().getUsers()) {
      auto span = opSpan[user];
      lo = std::min(lo, span.first);
      hi = std::max(hi, span.second);
      // If a user is inside an hlcf.loop outside `alloc`, extend to the loop.
      for (Operation *p = user->getParentOp();
           p && p != original.getOperation(); p = p->getParentOp()) {
        if (isa<M::HLCF::LoopOp>(p) && !p->isProperAncestor(alloc)) {
          auto lspan = opSpan[p];
          lo = std::min(lo, lspan.first);
          hi = std::max(hi, lspan.second);
        }
      }
    }
    if (lo > hi) {
      auto span = opSpan[alloc];
      lo = span.first;
      hi = span.second;
    }

    auto overlaps = [&](const CompactBucket &bucket) {
      for (auto [bLo, bHi] : bucket.intervals)
        if (!(hi < bLo || bHi < lo))
          return true;
      return false;
    };

    // Prefer an existing non-overlapping bucket with the exact same type;
    // otherwise overlay into any non-overlapping bucket (forming a pop.union).
    int chosen = -1;
    for (unsigned i = 0; i < allocBuckets.size(); ++i) {
      if (!overlaps(allocBuckets[i]) &&
          llvm::is_contained(allocBuckets[i].memberTypes, elemTy)) {
        chosen = static_cast<int>(i);
        break;
      }
    }
    if (chosen < 0) {
      for (unsigned i = 0; i < allocBuckets.size(); ++i) {
        if (!overlaps(allocBuckets[i])) {
          chosen = static_cast<int>(i);
          break;
        }
      }
    }
    if (chosen < 0) {
      chosen = static_cast<int>(allocBuckets.size());
      CompactBucket bucket;
      bucket.fieldIdx = static_cast<unsigned>(stateFields.size());
      bucket.memberTypes.push_back(elemTy);
      bucket.intervals.push_back({lo, hi});
      allocBuckets.push_back(std::move(bucket));
      stateFields.push_back(elemTy);
      fieldIsUnion.push_back(false);
    } else {
      auto &bucket = allocBuckets[chosen];
      bucket.intervals.push_back({lo, hi});
      if (!llvm::is_contained(bucket.memberTypes, elemTy)) {
        bucket.memberTypes.push_back(elemTy);
        stateFields[bucket.fieldIdx] = POP::UnionType::get(ctx, bucket.memberTypes);
        fieldIsUnion[bucket.fieldIdx] = true;
      }
    }
    rawSlotToField[rawSlot] = allocBuckets[chosen].fieldIdx;
  }

  // -------------------------------------------------------------------------
  // Per-local drop-flag discovery (Rust-style drop elaboration):
  // Find every promoted `StackAllocationOp` that has a `__deinit__`/`__del__`
  // call in `original`. Each such local gets a 1-byte `i8` drop flag in the
  // state struct (initialized to 0; set to 1 on init, cleared to 0 before
  // normal `__deinit__`), making mid-flight cancellation 100% sound for
  // conditional init, loop re-init, and strict LIFO drop order.
  // -------------------------------------------------------------------------
  struct TrackedDeinitLocal {
    unsigned rawSlot = 0;
    unsigned dropFlagFieldIdx = 0;
    unsigned initIdx = UINT_MAX;
    FlatSymbolRefAttr deinitSym;
    Type argType;
    bool passByValue = false;
    bool isOwnedArg = false;
    SmallVector<Operation *> initOps;
    SmallVector<CallOp> deinitCalls;
  };
  SmallVector<TrackedDeinitLocal> trackedDeinitLocals;
  DenseMap<unsigned, unsigned> rawSlotToTrackedIdx;

  DenseMap<unsigned, unsigned> ownedArgIdxToSlot;
  DenseSet<unsigned> ownedArgFrameSlots;
  for (auto [argIdx, frameSlot] : frameData.argsInFrame) {
    if (ownedMemArgPointeeTy.contains(argIdx)) {
      ownedArgIdxToSlot[argIdx] = frameSlot;
      ownedArgFrameSlots.insert(frameSlot);
    }
  }

  if (numSuspends > 0) {
    auto traceToPromotedSlot = [&](Value v) -> std::optional<unsigned> {
      SmallPtrSet<Operation *, 8> visited;
      while (Operation *def = v.getDefiningOp()) {
        if (!visited.insert(def).second)
          break;
        if (auto alloc = dyn_cast<StackAllocationOp>(def)) {
          auto it = frameData.valueToIndexInFrame.find(alloc.getResult());
          if (it != frameData.valueToIndexInFrame.end())
            return it->second;
          return std::nullopt;
        }
        if (auto bc = dyn_cast<PointerBitcastOp>(def)) {
          v = bc.getInput();
        } else {
          break;
        }
      }
      if (auto ba = dyn_cast<BlockArgument>(v)) {
        if (ba.getOwner() == original.getBody()) {
          auto it = ownedArgIdxToSlot.find(ba.getArgNumber());
          if (it != ownedArgIdxToSlot.end())
            return it->second;
        }
      }
      return std::nullopt;
    };

    original.walk([&](CallOp call) {
      if (call.getNumOperands() != 1)
        return;
      auto sym = call.getCalleeSymbol();
      if (!sym)
        return;
      StringRef name = sym.getLeafReference().getValue();
      if (!name.contains("::__deinit__") && !name.contains("::__del__"))
        return;
      Value argVal = call.getOperand(0);
      std::optional<unsigned> slotOpt = traceToPromotedSlot(argVal);
      bool passByValue = false;
      if (!slotOpt) {
        if (auto ld = argVal.getDefiningOp<LoadOp>()) {
          slotOpt = traceToPromotedSlot(ld.getOperand());
          passByValue = true;
        }
      }
      if (!slotOpt)
        return;
      unsigned rawSlot = *slotOpt;
      auto [it, inserted] = rawSlotToTrackedIdx.try_emplace(
          rawSlot, static_cast<unsigned>(trackedDeinitLocals.size()));
      if (inserted) {
        TrackedDeinitLocal info;
        info.rawSlot = rawSlot;
        info.deinitSym = FlatSymbolRefAttr::get(sym.getLeafReference());
        info.argType = argVal.getType();
        info.passByValue = passByValue;
        if (ownedArgFrameSlots.contains(rawSlot)) {
          info.isOwnedArg = true;
          info.initIdx = 0;
        }
        trackedDeinitLocals.push_back(std::move(info));
      }
      trackedDeinitLocals[it->second].deinitCalls.push_back(call);
    });

    // Find initialization ops for each tracked local (first write / __init__
    // call on the StackAllocationOp or its field GEPs).
    for (TrackedDeinitLocal &info : trackedDeinitLocals) {
      StackAllocationOp alloc = slotToAlloc.lookup(info.rawSlot);
      if (!alloc)
        continue;
      DenseSet<Operation *> deinitSet;
      for (CallOp c : info.deinitCalls) {
        deinitSet.insert(c.getOperation());
        if (auto ld = c.getOperand(0).getDefiningOp<LoadOp>())
          deinitSet.insert(ld.getOperation());
      }
      SmallVector<Value> ptrWorklist{alloc.getResult()};
      SmallPtrSet<Value, 8> seenPtrs;
      while (!ptrWorklist.empty()) {
        Value pv = ptrWorklist.pop_back_val();
        if (!seenPtrs.insert(pv).second)
          continue;
        for (OpOperand &u : pv.getUses()) {
          Operation *user = u.getOwner();
          if (deinitSet.contains(user) ||
              isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user))
            continue;
          if (auto gep = dyn_cast<StructGEPOp>(user)) {
            ptrWorklist.push_back(gep.getResult());
            continue;
          }
          if (auto bc = dyn_cast<PointerBitcastOp>(user)) {
            ptrWorklist.push_back(bc.getResult());
            continue;
          }
          if (auto st = dyn_cast<StoreOp>(user);
              st && u.getOperandNumber() == 1) {
            info.initOps.push_back(st);
            if (auto sp = opSpan.find(st); sp != opSpan.end())
              info.initIdx = std::min(info.initIdx, sp->second.first);
          } else if (auto c = dyn_cast<CallOp>(user)) {
            if (auto s = c.getCalleeSymbol();
                s && s.getLeafReference().getValue().contains("::__init__")) {
              info.initOps.push_back(c);
              if (auto sp = opSpan.find(c); sp != opSpan.end())
                info.initIdx = std::min(info.initIdx, sp->second.first);
            }
          }
        }
      }
    }

    // Drop any tracked local that has no recognizable init op (owned args
    // are initialized at spawn/init time).
    SmallVector<TrackedDeinitLocal> filtered;
    rawSlotToTrackedIdx.clear();
    for (TrackedDeinitLocal &info : trackedDeinitLocals) {
      if (!info.isOwnedArg && info.initOps.empty())
        continue;
      rawSlotToTrackedIdx[info.rawSlot] =
          static_cast<unsigned>(filtered.size());
      filtered.push_back(std::move(info));
    }
    trackedDeinitLocals = std::move(filtered);
  }

  // For OwnedMem (`var`) arguments, store the pointee value by-value inside the
  // state machine frame (instead of a dangling pointer into the caller's stack).
  for (auto [argIdx, frameSlot] : frameData.argsInFrame) {
    auto it = ownedMemArgPointeeTy.find(argIdx);
    if (it != ownedMemArgPointeeTy.end())
      frameData.frameTypes[frameSlot] = it->second;
  }

  // Assign dedicated fields to non-StackAllocation frame slots (args / SSA).
  for (unsigned rawSlot = 0; rawSlot < frameData.frameTypes.size(); ++rawSlot) {
    if (slotToAlloc.contains(rawSlot))
      continue;
    rawSlotToField[rawSlot] = static_cast<unsigned>(stateFields.size());
    stateFields.push_back(frameData.frameTypes[rawSlot]);
    fieldIsUnion.push_back(false);
  }

  // Allocate 1-byte `i8` drop flags for all tracked Deinitable locals.
  DenseSet<unsigned> dropFlagFields;
  DenseSet<unsigned> ownedArgDropFlagFields;
  for (TrackedDeinitLocal &info : trackedDeinitLocals) {
    info.dropFlagFieldIdx = static_cast<unsigned>(stateFields.size());
    dropFlagFields.insert(info.dropFlagFieldIdx);
    if (info.isOwnedArg)
      ownedArgDropFlagFields.insert(info.dropFlagFieldIdx);
    stateFields.push_back(b.getI8Type());
    fieldIsUnion.push_back(false);
  }

  auto stateStructType = StructType::get(ctx, stateFields);
  auto statePtrType = PointerType::get(stateStructType);
  auto ctxPtrType = PointerType::get(KGEN::NoneType::get(ctx));

  // Helper to get a typed pointer to a raw frame slot inside `%self`.
  auto getTypedSlotPtr = [&](Value basePtr, unsigned rawSlot, Type elemTy) -> Value {
    unsigned fieldIdx = rawSlotToField[rawSlot];
    Value ptr = StructGEPOp::create(b, basePtr, fieldIdx);
    if (fieldIsUnion[fieldIdx])
      ptr = PointerBitcastOp::create(b, PointerType::get(elemTy), ptr);
    return ptr;
  };

  // Build Poll[T] return type: !kgen.struct<(i1, T)> (or !kgen.struct<(i1)>
  // for void futures).
  ArrayRef<Type> origInputTypes = original.getArgumentTypes();
  ArrayRef<Type> origResultTypes = original.getResultTypes();
  SmallVector<Type> pollFields;
  pollFields.push_back(b.getI1Type());
  for (Type resTy : origResultTypes)
    pollFields.push_back(resTy);
  auto pollStructType = StructType::get(ctx, pollFields);

  StringRef baseName = original.getSymName();
  ExportKind exportKind = original.getExportKind();

  // If the function is exported with a linkage name (e.g. `@export("compute")`
  // in Mojo source), extract that clean unmangled prefix for C-ABI wrappers.
  std::string exportBase = baseName.str();
  if (auto ln = original.getLinkageName()) {
    if (auto strAttr = dyn_cast<mlir::StringAttr>(ln->getName()))
      exportBase = strAttr.getValue().str();
  }

  bool isMojoExport = (exportKind == ExportKind::Exported);

  // -------------------------------------------------------------------------
  // 1. Synthesize `@<name>_init` (skipped for `co.invoke`-only non-exported
  //    futures since `_spawn` initializes their state directly).
  // -------------------------------------------------------------------------
  auto helperLoc = mlir::UnknownLoc::get(ctx);
  if (!hasInvokeCallers || isMojoExport) {
    b.setInsertionPoint(original);
    SmallVector<Type> initInputs;
    SmallVector<Type> initResults;
    if (isMojoExport) {
      initInputs.push_back(ctxPtrType);
      for (Type t : origInputTypes)
        initInputs.push_back(t);
    } else {
      for (Type t : origInputTypes)
        initInputs.push_back(t);
      initResults.push_back(stateStructType);
    }
    auto initSig = FuncType::get(ctx, initInputs, initResults);
    auto initName = b.getStringAttr(
        isMojoExport ? (exportBase + "_init") : (baseName + "_init").str());
    auto initFunc =
        createFuncInSymtab(symtab, original, helperLoc, initName, initSig);
    initFunc.setExportKind(exportKind);
    if (isSelfReferential)
      initFunc->setAttr("selfReferential", UnitAttr::get(ctx));

    Block *initBlock = b.createBlock(&initFunc.getBodyRegion());
    for (Type argTy : initInputs)
      initBlock->addArgument(argTy, original.getLoc());
    b.setInsertionPointToStart(initBlock);

    // Map compacted fieldIdx -> argIndex for arguments that are live across suspends.
    DenseMap<unsigned, unsigned> fieldToArg;
    for (auto [argIdx, frameSlot] : frameData.argsInFrame)
      fieldToArg[rawSlotToField[frameSlot]] = argIdx;

    unsigned argOffset = isMojoExport ? 1u : 0u;
    unsigned firstLocalField = hasInvokeCallers ? 4u : 1u;
    SmallVector<Value> initValues;
    initValues.reserve(stateFields.size());
    // Field 0: initial state = 0 (Unpolled).
    initValues.push_back(ParamConstantOp::create(b, b.getI32IntegerAttr(0)));
    for (unsigned h = 1; h < firstLocalField; ++h) {
      initValues.push_back(
          ParamConstantOp::create(b, UninitMemAttr::get(stateFields[h])));
    }
    for (unsigned fieldIdx = firstLocalField; fieldIdx < stateFields.size();
         ++fieldIdx) {
      auto it = fieldToArg.find(fieldIdx);
      if (it != fieldToArg.end()) {
        Value argVal = initBlock->getArgument(argOffset + it->second);
        if (ownedMemArgPointeeTy.contains(it->second))
          argVal = LoadOp::create(b, argVal);
        initValues.push_back(argVal);
      } else if (dropFlagFields.contains(fieldIdx)) {
        int8_t initFlag = ownedArgDropFlagFields.contains(fieldIdx) ? 1 : 0;
        initValues.push_back(
            ParamConstantOp::create(b, b.getI8IntegerAttr(initFlag)));
      } else {
        initValues.push_back(ParamConstantOp::create(
            b, UninitMemAttr::get(stateFields[fieldIdx])));
      }
    }
    Value initState = StructCreateOp::create(b, stateStructType, initValues);
    if (isMojoExport) {
      Value typedOut =
          PointerBitcastOp::create(b, statePtrType, initBlock->getArgument(0));
      StoreOp::create(b, initState, typedOut);
      ReturnOp::create(b, ValueRange{});
    } else {
      ReturnOp::create(b, ValueRange{initState});
    }
  }

  // Collect per-state child drop registrations from `co.suspend` attributes:
  // If a `co.suspend` carries `drop_fn = @child_drop` and its body contains a
  // `kgen.call @__future_drop_target(%child_slot)`, record `(state -> (slot, @child_drop))`
  // so `_drop` calls `@child_drop(&self[slot])` only when dropped in that state.
  struct StateDropInfo {
    uint32_t stateNum;
    unsigned frameSlot;
    FlatSymbolRefAttr dropFn;
    Type slotArgType;
    bool passByValue = false;
  };
  SmallVector<StateDropInfo> stateDrops;

  // -------------------------------------------------------------------------
  // 2. Transform `original` into `@<name>_poll(%self, %ctx) -> Poll[T]`.
  // -------------------------------------------------------------------------
  b.setInsertionPoint(original);
  auto pollName = b.getStringAttr(
      isMojoExport ? (exportBase + "_poll") : (baseName + "_poll").str());
  Type pollSelfArgTy = isMojoExport ? ctxPtrType : statePtrType;
  auto pollSig =
      FuncType::get(ctx, {pollSelfArgTy, ctxPtrType}, {pollStructType});
  auto pollFunc = createFuncInSymtab(symtab, original, original.getLoc(),
                                     pollName, pollSig);
  pollFunc.setExportKind(exportKind);
  pollFunc.setCoroutineType(stateStructType);
  pollFunc->setAttr("futurePoll", UnitAttr::get(ctx));
  if (isSelfReferential)
    pollFunc->setAttr("selfReferential", UnitAttr::get(ctx));

  // Move original body into pollFunc so FrameData's Value/Operation pointers
  // remain valid without remapping.
  pollFunc.getBodyRegion().takeBody(original.getBodyRegion());

  Block &entryBlock = pollFunc.getBodyRegion().front();
  unsigned numOrigArgs = entryBlock.getNumArguments();

  // Insert (%self, %ctx) at the front of the entry block.
  Value selfArg =
      entryBlock.insertArgument(0u, pollSelfArgTy, original.getLoc());
  Value ctxPtr =
      entryBlock.insertArgument(1u, ctxPtrType, original.getLoc());
  Value selfPtr = selfArg;
  if (isMojoExport) {
    b.setInsertionPointToStart(&entryBlock);
    selfPtr = PointerBitcastOp::create(b, statePtrType, selfArg);
  }

  // Replace each use of an original argument with a load from `%self` right
  // before the using op, so loads always dominate their uses even after
  // `co.suspend` splits the function into separate resume blocks.
  for (auto [argIdx, frameSlot] : frameData.argsInFrame) {
    Value origArg = entryBlock.getArgument(2 + argIdx);
    SmallVector<OpOperand *> uses;
    for (OpOperand &u : origArg.getUses())
      uses.push_back(&u);
    auto ownedIt = ownedMemArgPointeeTy.find(argIdx);
    for (OpOperand *u : uses) {
      b.setInsertionPoint(u->getOwner());
      if (ownedIt != ownedMemArgPointeeTy.end()) {
        Value slotPtr = getTypedSlotPtr(selfPtr, frameSlot, ownedIt->second);
        if (slotPtr.getType() != origArg.getType())
          slotPtr = PointerBitcastOp::create(b, origArg.getType(), slotPtr);
        u->set(slotPtr);
      } else {
        Value slotPtr = getTypedSlotPtr(selfPtr, frameSlot, origArg.getType());
        Value loaded = LoadOp::create(b, slotPtr);
        u->set(loaded);
      }
    }
  }

  // Erase the original function arguments (indices 2 .. 2+numOrigArgs).
  if (numOrigArgs > 0) {
    llvm::BitVector toErase(entryBlock.getNumArguments(), false);
    for (unsigned i = 0; i < numOrigArgs; ++i)
      toErase.set(2 + i);
    entryBlock.eraseArguments(toErase);
  }

  // Rewrite all live-across-suspend locals to store into / load from `%self`.
  FrameInterface &frame = *frameData.frame;
  SmallVector<Operation *> opsToErase;
  DenseSet<Operation *> erasedOps;
  auto markForErase = [&](Operation *op) {
    if (erasedOps.insert(op).second)
      opsToErase.push_back(op);
  };
  SmallVector<Operation *> allOps;
  pollFunc.walk([&](Operation *op) {
    if (op != pollFunc.getOperation())
      allOps.push_back(op);
  });

  // Track which GEP Value corresponds to which frame slot (for child drops).
  DenseMap<Value, unsigned> gepToFrameSlot;

  // First pass: spill definitions that are in the frame, and replace
  // StackAllocationOps with GEP into `%self` at entryBlock start so they
  // dominate all resume blocks.
  for (Operation *op : allOps) {
    if (erasedOps.contains(op))
      continue;
    if (auto alloc = dyn_cast<StackAllocationOp>(op)) {
      auto it = frameData.valueToIndexInFrame.find(alloc.getResult());
      if (it != frameData.valueToIndexInFrame.end()) {
        // Defer erasing lifetime.start / lifetime.end markers until after
        // Pass 1 & Pass 2 finish iterating `allOps` (avoids UAF on `allOps`).
        for (Operation *user :
             llvm::make_early_inc_range(alloc.getResult().getUsers())) {
          if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user))
            markForErase(user);
        }
        b.setInsertionPointToStart(&entryBlock);
        Value slotPtr = getTypedSlotPtr(
            selfPtr, it->second, frameData.frameTypes[it->second]);
        gepToFrameSlot[slotPtr] = it->second;
        alloc.getResult().replaceAllUsesWith(slotPtr);
        markForErase(alloc);
      }
      continue;
    }

    // Replace `kgen.call @__future_ctx()` (including mangled Mojo
    // `std::futures::__future_ctx()`) with `%ctx`.
    if (auto call = dyn_cast<CallOp>(op)) {
      if (auto sym = call.getCalleeSymbol();
          sym && sym.getLeafReference().getValue().contains("__future_ctx")) {
        call.getResult(0).replaceAllUsesWith(ctxPtr);
        markForErase(call);
        continue;
      }
    }

    for (Value res : op->getResults()) {
      auto it = frameData.valueToIndexInFrame.find(res);
      if (it == frameData.valueToIndexInFrame.end())
        continue;
      b.setInsertionPointAfter(op);
      Value slotPtr = getTypedSlotPtr(selfPtr, it->second, res.getType());
      StoreOp::create(b, res, slotPtr);
    }

    // Spill block arguments of nested regions (e.g. loop/if block args) if
    // they cross a suspend.
    for (Region &region : op->getRegions()) {
      for (Block &blk : region) {
        for (BlockArgument arg : blk.getArguments()) {
          auto it = frameData.valueToIndexInFrame.find(arg);
          if (it == frameData.valueToIndexInFrame.end())
            continue;
          b.setInsertionPointToStart(&blk);
          Value slotPtr = getTypedSlotPtr(selfPtr, it->second, arg.getType());
          StoreOp::create(b, arg, slotPtr);
        }
      }
    }
  }

  // Extract per-state drop markers BEFORE pass 2 rewrites operands to frame
  // loads (so `raw_slot` and `raw_fn` still trace directly back to their
  // `gepToFrameSlot` GEP and `CreateFuncPtrOp` definitions, even at -O0 where
  // locals are stored into temporary StackAllocationOps).
  auto stripBitcasts = [&](Value v) -> Value {
    SmallPtrSet<Operation *, 8> visited;
    while (Operation *def = v.getDefiningOp()) {
      if (!visited.insert(def).second)
        break;
      if (gepToFrameSlot.contains(v))
        return v;
      if (auto bc = dyn_cast<PointerBitcastOp>(def)) {
        v = bc.getInput();
      } else if (auto se = dyn_cast<StructExtractOp>(def)) {
        v = se.getOperand();
      } else if (auto sc = dyn_cast<StructCreateOp>(def);
                 sc && sc.getNumOperands() == 1) {
        v = sc.getOperand(0);
      } else if (auto ld = dyn_cast<LoadOp>(def)) {
        Value addr = ld.getOperand();
        Value storedVal;
        unsigned storeCount = 0;
        for (OpOperand &u : addr.getUses()) {
          if (auto st = dyn_cast<StoreOp>(u.getOwner());
              st && u.getOperandNumber() == 1) {
            storedVal = st.getOperand(0);
            ++storeCount;
          }
        }
        if (storeCount == 1 && storedVal)
          v = storedVal;
        else
          break;
      } else {
        break;
      }
    }
    return v;
  };
  SmallVector<Operation *> dropMarkers;
  pollFunc.walk([&](SuspendOp suspend) {
    uint32_t stateNum = suspend.getState().value();
    suspend.getBody().walk([&](Operation *susOp) {
      if (auto extCall = dyn_cast<ExternalCallOp>(susOp)) {
        if (extCall.getCallee().getValue() != "__future_drop_on_cancel" ||
            extCall.getNumOperands() < 2)
          return;
        Value target = stripBitcasts(extCall.getOperand(0));
        Value fnVal = stripBitcasts(extCall.getOperand(1));
        FlatSymbolRefAttr dropSym;
        Type expectedArgTy = target.getType();
        if (auto cfp = fnVal.getDefiningOp<CreateFuncPtrOp>()) {
          if (auto fs = cfp.getCalleeSymbol()) {
            dropSym = FlatSymbolRefAttr::get(fs.getLeafReference());
            auto fnTy =
                cast<FuncTypeGeneratorType>(cfp.getCallee().getType())
                    .getBody()
                    .getValues();
            if (fnTy.getNumInputs() == 1)
              expectedArgTy = fnTy.getInput(0);
          }
        } else if (auto pc = fnVal.getDefiningOp<ParamConstantOp>()) {
          if (auto fsg = FuncSymbolGenerator::dynCast(pc.getValue())) {
            dropSym = FlatSymbolRefAttr::get(
                fsg.getSymbol().getLeafReference());
            auto fnTy = fsg.getType().getBody().getValues();
            if (fnTy.getNumInputs() == 1)
              expectedArgTy = fnTy.getInput(0);
          }
        }
        auto slotIt = gepToFrameSlot.find(target);
        if (dropSym && slotIt != gepToFrameSlot.end()) {
          stateDrops.push_back(StateDropInfo{
              stateNum, slotIt->second, dropSym, expectedArgTy});
        }
        dropMarkers.push_back(extCall);
        return;
      }
      auto call = dyn_cast<CallOp>(susOp);
      if (!call)
        return;
      auto sym = call.getCalleeSymbol();
      if (!sym)
        return;
      if (sym.getLeafReference().getValue() == "__future_drop_target") {
        if (auto dropAttr =
                call->getAttrOfType<FlatSymbolRefAttr>("drop_fn")) {
          Value target = stripBitcasts(call.getOperand(0));
          auto slotIt = gepToFrameSlot.find(target);
          if (slotIt != gepToFrameSlot.end()) {
            stateDrops.push_back(StateDropInfo{
                stateNum, slotIt->second, dropAttr, target.getType()});
          }
        }
        dropMarkers.push_back(call);
      }
    });
  });

  // Wire per-local drop flags in `pollFunc`:
  //   - Set flag = 1 right after each init op (store / `__init__`).
  //   - Clear flag = 0 right before each normal `__deinit__` call.
  // Also skip any slot already handled by an explicit `__future_drop_on_cancel`
  // marker so child futures aren't double-dropped.
  DenseSet<unsigned> explicitDropSlots;
  for (const StateDropInfo &info : stateDrops)
    explicitDropSlots.insert(info.frameSlot);

  for (TrackedDeinitLocal &info : trackedDeinitLocals) {
    if (explicitDropSlots.contains(info.rawSlot))
      continue;
    for (Operation *initOp : info.initOps) {
      b.setInsertionPointAfter(initOp);
      Value flagPtr = StructGEPOp::create(b, selfPtr, info.dropFlagFieldIdx);
      Value oneI8 = ParamConstantOp::create(b, b.getI8IntegerAttr(1));
      StoreOp::create(b, oneI8, flagPtr);
    }
    for (CallOp deinitCall : info.deinitCalls) {
      b.setInsertionPoint(deinitCall);
      Value flagPtr = StructGEPOp::create(b, selfPtr, info.dropFlagFieldIdx);
      Value zeroI8 = ParamConstantOp::create(b, b.getI8IntegerAttr(0));
      StoreOp::create(b, zeroI8, flagPtr);
    }
  }

  // Second pass: reload operands whose uses cross a suspension point.
  for (Operation *op : allOps) {
    if (erasedOps.contains(op) || !frame.isTracked(op))
      continue;
    for (OpOperand &use : op->getOpOperands()) {
      Value val = use.get();
      auto it = frameData.valueToIndexInFrame.find(val);
      if (it == frameData.valueToIndexInFrame.end())
        continue;
      if (isa_and_nonnull<StackAllocationOp>(val.getDefiningOp()))
        continue;
      if (!frame.crossesSuspend(use))
        continue;
      b.setInsertionPoint(op);
      Value slotPtr = getTypedSlotPtr(selfPtr, it->second, val.getType());
      Value reloaded = LoadOp::create(b, slotPtr);
      use.set(reloaded);
    }
  }

  for (Operation *m : dropMarkers)
    m->erase();
  for (Operation *op : opsToErase)
    op->erase();

  // Third pass: lower `co.suspend` (update state + wire %ctx) and
  // `hlcf.return` (set state = Done + pack Poll.Ready).
  pollFunc.walk([&](Operation *op) {
    if (auto suspend = dyn_cast<SuspendOp>(op)) {
      b.setInsertionPoint(suspend);
      uint32_t stateNum = suspend.getState().value();
      Value stateConst =
          ParamConstantOp::create(b, b.getI32IntegerAttr(stateNum));
      Value stateSlot = StructGEPOp::create(b, selfPtr, kFutureStateField);
      StoreOp::create(b, stateConst, stateSlot);

      // Replace suspend body's `%hdl` argument (if any) with `%ctx`.
      Block &susBlock = suspend.getBody().front();
      if (susBlock.getNumArguments() > 0) {
        susBlock.getArgument(0).replaceAllUsesWith(ctxPtr);
        susBlock.eraseArgument(0);
      }
    } else if (auto ret = dyn_cast<ReturnOp>(op)) {
      b.setInsertionPoint(ret);
      Value doneConst =
          ParamConstantOp::create(b, b.getI32IntegerAttr(doneState));
      Value stateSlot = StructGEPOp::create(b, selfPtr, kFutureStateField);
      StoreOp::create(b, doneConst, stateSlot);

      SmallVector<Value> readyFields;
      readyFields.push_back(ParamConstantOp::create(b, b.getBoolAttr(true)));
      for (Value v : ret.getOperands())
        readyFields.push_back(v);
      Value readyVal = StructCreateOp::create(b, pollStructType, readyFields);
      ReturnOp::create(b, ValueRange{readyVal});
      ret.erase();
    }
  });

  // -------------------------------------------------------------------------
  // 3. Synthesize `@<name>_drop(%self)` with per-state child cancellation.
  // -------------------------------------------------------------------------
  b.setInsertionPoint(original);
  Type dropSelfArgTy = isMojoExport ? ctxPtrType : statePtrType;
  auto dropSig = FuncType::get(ctx, {dropSelfArgTy}, {});
  auto dropName = b.getStringAttr(
      isMojoExport ? (exportBase + "_drop") : (baseName + "_drop").str());
  auto dropFunc =
      createFuncInSymtab(symtab, original, helperLoc, dropName, dropSig);
  dropFunc.setExportKind(exportKind);

  Block *dropBlock = b.createBlock(&dropFunc.getBodyRegion());
  Value dropSelfArg = dropBlock->addArgument(dropSelfArgTy, original.getLoc());
  b.setInsertionPointToStart(dropBlock);
  Value dropSelf = dropSelfArg;
  if (isMojoExport)
    dropSelf = PointerBitcastOp::create(b, statePtrType, dropSelfArg);
  Value dropStateSlot = StructGEPOp::create(b, dropSelf, kFutureStateField);

  if (!stateDrops.empty()) {
    Value curState = LoadOp::create(b, dropStateSlot);
    auto si32ScalarTy = SIMDType::get(ctx, 1, KGENDType(KGENDType::si32));
    Value curStateScalar =
        CastFromBuiltinOp::create(b, si32ScalarTy, curState);

    for (const StateDropInfo &info : stateDrops) {
      Value expected = ParamConstantOp::create(
          b, SIMDAttr::get(int64_t(info.stateNum), si32ScalarTy));
      Value isMatch =
          POP::CmpOp::create(b, KGEN::CmpPredicate::EQ, curStateScalar, expected);
      auto ifOp = M::HLCF::IfOp::create(b, TypeRange{}, isMatch,
                                        /*numElifRegions=*/0u);
      if (ifOp.getThenRegion().empty())
        b.createBlock(&ifOp.getThenRegion());
      b.setInsertionPointToStart(&ifOp.getThenRegion().front());
      Value childPtr = getTypedSlotPtr(
          dropSelf, info.frameSlot, frameData.frameTypes[info.frameSlot]);
      Value dropArg;
      if (info.passByValue) {
        dropArg = LoadOp::create(b, childPtr);
      } else {
        dropArg = childPtr;
        if (dropArg.getType() != info.slotArgType)
          dropArg = PointerBitcastOp::create(b, info.slotArgType, dropArg);
      }
      auto calleeSig = FuncType::get(ctx, {info.slotArgType}, {});
      auto callee = FuncSymbolGenerator::getParamLess(info.dropFn, calleeSig);
      CallOp::create(b, callee, ValueRange{dropArg});
      M::HLCF::YieldOp::create(b);
      if (ifOp.getElseRegion().empty())
        b.createBlock(&ifOp.getElseRegion());
      b.setInsertionPointToStart(&ifOp.getElseRegion().front());
      M::HLCF::YieldOp::create(b);
      b.setInsertionPointAfter(ifOp);
    }
  }

  // Drop-flag-guarded per-local destructors in strict reverse initialization
  // order (LIFO) — only when cancelled mid-flight (`curState != doneState`).
  // On normal completion (`curState == doneState`), Mojo's own ASAP destructor
  // has already destroyed all non-returned locals before `ReturnOp`, and any
  // local moved out via `return local^` must NOT be double-freed here.
  if (!trackedDeinitLocals.empty()) {
    SmallVector<const TrackedDeinitLocal *> lifoLocals;
    for (const TrackedDeinitLocal &info : trackedDeinitLocals) {
      if (!explicitDropSlots.contains(info.rawSlot))
        lifoLocals.push_back(&info);
    }
    llvm::sort(lifoLocals, [](const TrackedDeinitLocal *a,
                              const TrackedDeinitLocal *b) {
      return a->initIdx > b->initIdx; // LIFO: newest initialized dropped first!
    });

    if (!lifoLocals.empty()) {
      Value curStateDrop = LoadOp::create(b, dropStateSlot);
      auto si32ScalarTy = SIMDType::get(ctx, 1, KGENDType(KGENDType::si32));
      Value curStateScalar =
          CastFromBuiltinOp::create(b, si32ScalarTy, curStateDrop);
      Value doneScalar =
          ParamConstantOp::create(b, SIMDAttr::get(int64_t(doneState), si32ScalarTy));
      Value isNotDone =
          POP::CmpOp::create(b, KGEN::CmpPredicate::NE, curStateScalar, doneScalar);
      auto ifNotDone = M::HLCF::IfOp::create(b, TypeRange{}, isNotDone,
                                             /*numElifRegions=*/0u);
      if (ifNotDone.getThenRegion().empty())
        b.createBlock(&ifNotDone.getThenRegion());
      b.setInsertionPointToStart(&ifNotDone.getThenRegion().front());

      auto si8ScalarTy = SIMDType::get(ctx, 1, KGENDType(KGENDType::si8));
      Value oneSi8 =
          ParamConstantOp::create(b, SIMDAttr::get(int64_t(1), si8ScalarTy));
      Value zeroI8 = ParamConstantOp::create(b, b.getI8IntegerAttr(0));

      for (const TrackedDeinitLocal *info : lifoLocals) {
        Value flagPtr = StructGEPOp::create(b, dropSelf, info->dropFlagFieldIdx);
        Value flagVal = LoadOp::create(b, flagPtr);
        Value flagScalar = CastFromBuiltinOp::create(b, si8ScalarTy, flagVal);
        Value isLive =
            POP::CmpOp::create(b, KGEN::CmpPredicate::EQ, flagScalar, oneSi8);
        auto ifLive = M::HLCF::IfOp::create(b, TypeRange{}, isLive,
                                            /*numElifRegions=*/0u);
        if (ifLive.getThenRegion().empty())
          b.createBlock(&ifLive.getThenRegion());
        b.setInsertionPointToStart(&ifLive.getThenRegion().front());
        StoreOp::create(b, zeroI8, flagPtr);
        Value localPtr = getTypedSlotPtr(
            dropSelf, info->rawSlot, frameData.frameTypes[info->rawSlot]);
        Value dropArg;
        if (info->passByValue) {
          dropArg = LoadOp::create(b, localPtr);
        } else {
          dropArg = localPtr;
          if (dropArg.getType() != info->argType)
            dropArg = PointerBitcastOp::create(b, info->argType, dropArg);
        }
        auto calleeSig = FuncType::get(ctx, {info->argType}, {});
        auto callee = FuncSymbolGenerator::getParamLess(info->deinitSym, calleeSig);
        CallOp::create(b, callee, ValueRange{dropArg});
        M::HLCF::YieldOp::create(b);
        if (ifLive.getElseRegion().empty())
          b.createBlock(&ifLive.getElseRegion());
        b.setInsertionPointToStart(&ifLive.getElseRegion().front());
        M::HLCF::YieldOp::create(b);
        b.setInsertionPointAfter(ifLive);
      }

      M::HLCF::YieldOp::create(b);
      if (ifNotDone.getElseRegion().empty())
        b.createBlock(&ifNotDone.getElseRegion());
      b.setInsertionPointToStart(&ifNotDone.getElseRegion().front());
      M::HLCF::YieldOp::create(b);
      b.setInsertionPointAfter(ifNotDone);
    }
  }

  Value doneValDrop =
      ParamConstantOp::create(b, b.getI32IntegerAttr(doneState));
  StoreOp::create(b, doneValDrop, dropStateSlot);
  ReturnOp::create(b, ValueRange{});

  // -------------------------------------------------------------------------
  // 4. For `co.invoke` callers (normal Mojo `var fut = foo(args)` returning
  //    `std.futures.AsyncFuture`), synthesize:
  //      - `@<name>_poll_vt(hdl_u64, ctx_u64, out_u64) -> ui8`
  //      - `@<name>_drop_vt(hdl_u64)`
  //      - `@<name>_spawn(args...) -> !kgen.pointer<!State>`
  //    and rewrite every `co.invoke @<name>(args...)` to call `@<name>_spawn`.
  // -------------------------------------------------------------------------
  if (hasInvokeCallers) {
    auto ui8Ty = SIMDType::get(ctx, 1, KGENDType(KGENDType::ui8));
    auto indexTy = SIMDType::getScalarIndexType(ctx);

    // 4a. `@<name>_poll_vt`:
    //   - Non-throwing: `(hdl_ptr, ctx_ptr, out_ptr) -> ui8` (0=Pending, 1=Ready)
    //   - Throwing:     `(hdl_ptr, ctx_ptr, out_ptr, err_ptr) -> ui8` (0=Pending, 1=Ready, 2=Raised)
    b.setInsertionPoint(original);
    SmallVector<Type> pollVtInputs{ctxPtrType, ctxPtrType, ctxPtrType};
    if (isThrowing)
      pollVtInputs.push_back(ctxPtrType);
    auto pollVtSig = FuncType::get(ctx, pollVtInputs, {ui8Ty});
    auto pollVtName = b.getStringAttr((baseName + "_poll_vt").str());
    auto pollVtFunc =
        createFuncInSymtab(symtab, original, helperLoc, pollVtName, pollVtSig);
    Block *pvBlk = b.createBlock(&pollVtFunc.getBodyRegion());
    Value pvHdl = pvBlk->addArgument(ctxPtrType, original.getLoc());
    Value ctxPtrVt = pvBlk->addArgument(ctxPtrType, original.getLoc());
    Value outPtrVt = pvBlk->addArgument(ctxPtrType, original.getLoc());
    Value errPtrVt =
        isThrowing ? Value(pvBlk->addArgument(ctxPtrType, original.getLoc()))
                   : Value();
    b.setInsertionPointToStart(pvBlk);
    Value selfPtrVt = PointerBitcastOp::create(b, statePtrType, pvHdl);
    for (auto [argIdx, frameSlot] : frameData.argsInFrame) {
      if (argIdx == byRefResultArgIdx) {
        Value resSlot = getTypedSlotPtr(
            selfPtrVt, frameSlot, frameData.frameTypes[frameSlot]);
        Value outAsResPtr = PointerBitcastOp::create(
            b, frameData.frameTypes[frameSlot], outPtrVt);
        StoreOp::create(b, outAsResPtr, resSlot);
      } else if (isThrowing && argIdx == byRefErrorArgIdx) {
        Value errSlot = getTypedSlotPtr(
            selfPtrVt, frameSlot, frameData.frameTypes[frameSlot]);
        Value errAsPtr = PointerBitcastOp::create(
            b, frameData.frameTypes[frameSlot], errPtrVt);
        StoreOp::create(b, errAsPtr, errSlot);
      }
    }
    auto pollCallee = FuncSymbolGenerator::get(pollFunc);
    Value pollSelfArg = isMojoExport ? pvHdl : selfPtrVt;
    Value pollRes =
        CallOp::create(b, pollCallee, ValueRange{pollSelfArg, ctxPtrVt})
            .getResult(0);
    Value readyI1 = StructExtractOp::create(b, pollRes, 0);
    Value readySb = CastFromBuiltinOp::create(
        b, SIMDType::getScalarBoolType(ctx), readyI1);
    auto ifReady = M::HLCF::IfOp::create(b, TypeRange{ui8Ty}, readySb,
                                         /*numElifRegions=*/0u);
    if (ifReady.getThenRegion().empty())
      b.createBlock(&ifReady.getThenRegion());
    b.setInsertionPointToStart(&ifReady.getThenRegion().front());
    if (isThrowing && !origResultTypes.empty()) {
      // Throwing kgen.func returns a bool (`did_raise`) in pollRes[1].
      Value didRaiseVal = StructExtractOp::create(b, pollRes, 1);
      Value didRaiseSb =
          isa<IntegerType>(didRaiseVal.getType())
              ? Value(CastFromBuiltinOp::create(
                    b, SIMDType::getScalarBoolType(ctx), didRaiseVal))
              : didRaiseVal;
      auto ifRaised = M::HLCF::IfOp::create(b, TypeRange{ui8Ty}, didRaiseSb,
                                            /*numElifRegions=*/0u);
      if (ifRaised.getThenRegion().empty())
        b.createBlock(&ifRaised.getThenRegion());
      b.setInsertionPointToStart(&ifRaised.getThenRegion().front());
      Value twoUi8 =
          ParamConstantOp::create(b, SIMDAttr::get(uint64_t(2), ui8Ty));
      M::HLCF::YieldOp::create(b, ValueRange{twoUi8});
      if (ifRaised.getElseRegion().empty())
        b.createBlock(&ifRaised.getElseRegion());
      b.setInsertionPointToStart(&ifRaised.getElseRegion().front());
      Value oneUi8 =
          ParamConstantOp::create(b, SIMDAttr::get(uint64_t(1), ui8Ty));
      M::HLCF::YieldOp::create(b, ValueRange{oneUi8});
      b.setInsertionPointAfter(ifRaised);
      M::HLCF::YieldOp::create(b, ValueRange{ifRaised.getResult(0)});
    } else {
      if (!origResultTypes.empty()) {
        Value readyVal = StructExtractOp::create(b, pollRes, 1);
        Value typedValOut = PointerBitcastOp::create(
            b, PointerType::get(origResultTypes[0]), outPtrVt);
        StoreOp::create(b, readyVal, typedValOut);
      }
      Value oneUi8 =
          ParamConstantOp::create(b, SIMDAttr::get(uint64_t(1), ui8Ty));
      M::HLCF::YieldOp::create(b, ValueRange{oneUi8});
    }
    if (ifReady.getElseRegion().empty())
      b.createBlock(&ifReady.getElseRegion());
    b.setInsertionPointToStart(&ifReady.getElseRegion().front());
    Value zeroUi8 =
        ParamConstantOp::create(b, SIMDAttr::get(uint64_t(0), ui8Ty));
    M::HLCF::YieldOp::create(b, ValueRange{zeroUi8});
    b.setInsertionPointAfter(ifReady);
    ReturnOp::create(b, ValueRange{ifReady.getResult(0)});

    // 4b. `@<name>_drop_vt(hdl_ptr)`
    b.setInsertionPoint(original);
    auto dropVtSig = FuncType::get(ctx, {ctxPtrType}, {});
    auto dropVtName = b.getStringAttr((baseName + "_drop_vt").str());
    auto dropVtFunc =
        createFuncInSymtab(symtab, original, helperLoc, dropVtName, dropVtSig);
    Block *dvBlk = b.createBlock(&dropVtFunc.getBodyRegion());
    Value dvHdl = dvBlk->addArgument(ctxPtrType, original.getLoc());
    b.setInsertionPointToStart(dvBlk);
    Value dvSelf = PointerBitcastOp::create(b, statePtrType, dvHdl);
    auto dropCallee = FuncSymbolGenerator::get(dropFunc);
    Value dropSelfArg2 = isMojoExport ? dvHdl : dvSelf;
    CallOp::create(b, dropCallee, ValueRange{dropSelfArg2});
    AlignedFreeOp::create(b, dvSelf);
    ReturnOp::create(b, ValueRange{});

    // 4c. `@<name>_spawn(invokeArgs...) -> !kgen.pointer<!State>`
    // Exclude ByRefResult from spawn inputs (the caller passes the output slot
    // on poll, never at spawn; passing uninit to a `noundef` ptr arg is UB at -O2).
    b.setInsertionPoint(original);
    SmallVector<Type> spawnInputTypes;
    DenseMap<unsigned, unsigned> origArgToSpawnArg;
    for (unsigned i = 0; i < origInputTypes.size(); ++i) {
      if (static_cast<int>(i) == byRefResultArgIdx ||
          static_cast<int>(i) == byRefErrorArgIdx)
        continue;
      origArgToSpawnArg[i] = static_cast<unsigned>(spawnInputTypes.size());
      spawnInputTypes.push_back(origInputTypes[i]);
    }
    auto spawnSig = FuncType::get(ctx, spawnInputTypes, {statePtrType});
    auto spawnName = b.getStringAttr((baseName + "_spawn").str());
    auto spawnFunc =
        createFuncInSymtab(symtab, original, helperLoc, spawnName, spawnSig);
    Block *spBlk = b.createBlock(&spawnFunc.getBodyRegion());
    for (Type argTy : spawnInputTypes)
      spBlk->addArgument(argTy, original.getLoc());
    b.setInsertionPointToStart(spBlk);

    std::optional<int64_t> size =
        DataLayoutInterface::getTypeStoreSize(targetInfo, stateStructType);
    std::optional<int64_t> align =
        DataLayoutInterface::getTypeABIAlign(targetInfo, stateStructType);
    Value sizeVal = ParamConstantOp::create(
        b, SIMDAttr::get(uint64_t(size.value()), indexTy));
    Value alignVal = ParamConstantOp::create(
        b, SIMDAttr::get(uint64_t(align.value()), indexTy));
    Value mem = AlignedAllocOp::create(b, statePtrType,
                                       ValueRange{alignVal, sizeVal});

    // Initialize state = 0 and all drop flags = 0.
    Value zeroState = ParamConstantOp::create(b, b.getI32IntegerAttr(0));
    StoreOp::create(b, zeroState, StructGEPOp::create(b, mem, 0));
    if (!dropFlagFields.empty()) {
      Value zeroFlag = ParamConstantOp::create(b, b.getI8IntegerAttr(0));
      Value oneFlag = ParamConstantOp::create(b, b.getI8IntegerAttr(1));
      for (unsigned flagIdx : dropFlagFields) {
        Value f = ownedArgDropFlagFields.contains(flagIdx) ? oneFlag : zeroFlag;
        StoreOp::create(b, f, StructGEPOp::create(b, mem, flagIdx));
      }
    }

    // Store vtable pointers at fields 2 (CallbackFn) and 3 (ClosureState).
    Value pollVtPtr =
        CreateFuncPtrOp::create(b, FuncSymbolGenerator::get(pollVtFunc));
    Value pollVtOpaque = PointerBitcastOp::create(b, opaquePtrTy, pollVtPtr);
    StoreOp::create(b, pollVtOpaque, StructGEPOp::create(b, mem, 2));

    Value dropVtPtr =
        CreateFuncPtrOp::create(b, FuncSymbolGenerator::get(dropVtFunc));
    Value dropVtOpaque = PointerBitcastOp::create(b, opaquePtrTy, dropVtPtr);
    StoreOp::create(b, dropVtOpaque, StructGEPOp::create(b, mem, 3));

    // Store live arguments into their compacted frame slots.
    for (auto [argIdx, frameSlot] : frameData.argsInFrame) {
      auto spIt = origArgToSpawnArg.find(argIdx);
      if (spIt == origArgToSpawnArg.end())
        continue;
      Value slotPtr =
          getTypedSlotPtr(mem, frameSlot, frameData.frameTypes[frameSlot]);
      Value argVal = spBlk->getArgument(spIt->second);
      if (ownedMemArgPointeeTy.contains(argIdx))
        argVal = LoadOp::create(b, argVal);
      StoreOp::create(b, argVal, slotPtr);
    }
    ReturnOp::create(b, ValueRange{mem});

    // Rewrite every `co.invoke @<name>(args...)` to call `@<name>_spawn`.
    auto spawnCallee = FuncSymbolGenerator::get(spawnFunc);
    for (InvokeOp inv : invokeCallers) {
      OpBuilder invB(inv);
      Value spawned =
          CallOp::create(invB, inv.getLoc(), spawnCallee, inv.getOperands())
              .getResult(0);
      Type invResTy = inv->getResult(0).getType();
      Value replacement =
          isa<PointerType>(invResTy)
              ? Value(
                    PointerBitcastOp::create(invB, inv.getLoc(), invResTy, spawned))
              : Value(mlir::UnrealizedConversionCastOp::create(
                          invB, inv.getLoc(), invResTy, spawned)
                          .getResult(0));
      inv->getResult(0).replaceAllUsesWith(replacement);
      inv.erase();
    }
  }

  // Erase the original async function through SymbolTable to keep
  // SymbolTableAnalysis coherent for downstream passes.
  symtab.erase(original);
  return success();
}

void LowerFutureStateMachinesPass::runOnOperation() {
  ModuleOp module = getOperation();
  TargetInfoAttr targetInfo = lookupTargetInfo(module);
  auto &symtab =
      getAnalysis<mlir::SymbolTableAnalysis>().getTopLevelSymbolTable();
  auto &domInfo = getAnalysis<mlir::DominanceInfo>();

  SmallVector<FuncOp> futureFuncs;
  DenseSet<StringAttr> futureFuncNames;
  for (auto funcOp : module.getOps<FuncOp>()) {
    if (!funcOp.isAsync())
      continue;
    bool isFuture = funcOp->hasAttr("future_sm");
    if (!isFuture) {
      if (auto fnAttrs = funcOp.getFnAttrsAttr())
        isFuture = fnAttrs.contains("future_sm");
    }
    if (isFuture) {
      futureFuncs.push_back(funcOp);
      futureFuncNames.insert(funcOp.getSymNameAttr());
    }
  }

  // Detect direct or mutual recursion cycles among `@__future` functions.
  DenseMap<StringAttr, SmallVector<StringAttr>> callGraph;
  DenseMap<StringAttr, FuncOp> futureFuncByName;
  for (FuncOp funcOp : futureFuncs) {
    StringAttr src = funcOp.getSymNameAttr();
    futureFuncByName[src] = funcOp;
    funcOp.walk([&](InvokeOp inv) {
      StringAttr dst = inv.getCalleeSymbol().getLeafReference();
      if (futureFuncNames.contains(dst))
        callGraph[src].push_back(dst);
    });
  }
  // 0 = unvisited, 1 = visiting (on stack), 2 = done.
  DenseMap<StringAttr, uint8_t> color;
  std::function<bool(StringAttr)> hasCycle = [&](StringAttr node) -> bool {
    color[node] = 1;
    for (StringAttr next : callGraph[node]) {
      uint8_t c = color.lookup(next);
      if (c == 1)
        return true;
      if (c == 0 && hasCycle(next))
        return true;
    }
    color[node] = 2;
    return false;
  };
  for (FuncOp funcOp : futureFuncs) {
    StringAttr name = funcOp.getSymNameAttr();
    if (color.lookup(name) == 0 && hasCycle(name)) {
      funcOp.emitError(
          "recursive '@__future' function would have infinite state size; "
          "heap-box the recursive call with BoxedTask");
      return signalPassFailure();
    }
  }

  // Collect all `co.invoke` callers targeting each `@__future` function.
  DenseMap<StringAttr, SmallVector<InvokeOp>> invokeCallersMap;
  module.walk([&](InvokeOp inv) {
    StringAttr calleeName = inv.getCalleeSymbol().getLeafReference();
    if (futureFuncNames.contains(calleeName))
      invokeCallersMap[calleeName].push_back(inv);
  });

  for (FuncOp funcOp : futureFuncs) {
    auto callers = invokeCallersMap.lookup(funcOp.getSymNameAttr());
    if (failed(lowerFutureFunction(funcOp, symtab, domInfo, targetInfo,
                                   callers)))
      return signalPassFailure();
  }

  // Verify no remaining calls to `__future_ctx()` exist outside `@__future`
  // functions (would dereference an invalid sentinel pointer at runtime).
  bool invalidCtxCall = false;
  for (auto funcOp : module.getOps<FuncOp>()) {
    if (funcOp.getSymName().contains("__future_ctx"))
      continue;
    funcOp.walk([&](CallOp call) {
      if (auto sym = call.getCalleeSymbol();
          sym && sym.getLeafReference().getValue().contains("__future_ctx")) {
        call.emitError("current_context()/await_future() may only be called "
                       "inside a '@__future' async function");
        invalidCtxCall = true;
      }
    });
  }
  if (invalidCtxCall)
    return signalPassFailure();
}

} // namespace

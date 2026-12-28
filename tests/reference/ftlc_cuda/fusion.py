"""Compose guarded, independent FP32 maps by forwarding SSA values between stages."""

from dataclasses import dataclass
import re

from .extensions import IDENTIFIER
from .ir import Instruction, KernelBody, function, parse_blocks
from .matching import Block, Matcher, Pattern
from .patterns import INDEX, NORMALIZE_EXP, WORD_SHIFT, address, below, read, write
from .reduction_rules import STRIDED_SUM
from .source import Kernel, Parameter, parameter

CALLS = {"@ftlc_min_f32", "@ftlc_max_f32", "@ftlc_exp_f32"}
INDEX_OPS = {"Arg", "ZExt", "Shl", "Add", "Mul", "Ult", "Uge", "Ugt", "Ule"}
MIN_STAGES = 2  # A forwarding edge requires a producer and a consumer.


@dataclass
class Stage:
    params: tuple
    output: str
    loads: dict
    operations: list
    result: str


def inspect_stage(kernel, ir):
    params = tuple(p for p in kernel.inputs if not p.builtin)
    if (not params or params[-1].spec != "unsigned" or any(p.shared_bytes for p in kernel.inputs)
            or any(p.spec not in ("float*", "float") for p in params[:-1])):
        raise ValueError("expected FP32 pointers/scalars followed by an unsigned count")

    blocks = parse_blocks(function(ir, kernel.signature))
    body = KernelBody(blocks, kernel.inputs)
    matcher = Matcher(body, Pattern({"n": "unsigned", "base": "float*"}, {}))
    head = next(iter(blocks.values()))
    edges = matcher.branch(head[-1], below(INDEX, "n", ("active",)))
    if not edges or len(blocks) != 3 or matcher.args.get("n") != params[-1].symbol:
        raise ValueError("expected one unsigned global-index guard")
    active, done = (edge[0] for edge in edges)
    block = blocks[active]
    # An early return has two Ret instructions instead of a shared exit.
    ret = Instruction("", "", "Ret", ())
    if (blocks[done] != [ret] or block[-1] not in (ret, Instruction("", "", "Br", (done,)))
            or len(block) < 2 or block[-2].op != "Store.f32"):
        raise ValueError("expected a single store followed by an exit")

    def pointer(operand):
        matcher.args.pop("base", None)
        if not matcher.value(operand, address("base", INDEX)):
            raise ValueError("access must use this thread's global index")
        return matcher.args["base"]

    dest, result = block[-2].args
    output = pointer(dest)
    loads, operations = {}, []
    for inst in head[:-1] + block[:-2]:
        if inst.op in INDEX_OPS:
            continue
        if inst.kind != "f32":
            raise ValueError(f"unsupported map operation {inst.op}")
        if inst.op == "Load.sf32" and inst in block:
            loads[inst.result] = pointer(inst.args[0])
        elif inst.op in KernelBody.arithmetic or inst.op in ("FNeg", "FAbs"):
            operations.append(inst)
        elif inst.op == "Call" and inst.args[0].partition(" ")[0] in CALLS:
            operations.append(inst)
        else:
            raise ValueError(f"unsupported map operation {inst.op}")
    if output in loads.values() or not loads:
        raise ValueError("expected independent inputs and a write-only output")
    scalars = {i.result: kernel.inputs[int(i.args[0][1:])].symbol for i in head
               if i.op == "Arg" and i.kind == "f32"}
    return Stage(params[:-1], output, {**loads, **scalars}, operations, result)


class Pipeline:
    """Create a single bounds check, a shared byte offset and one final store."""

    def __init__(self, reduce):
        self.inputs = []
        self.head = []
        self.active = []
        self.serial = 0
        block, threads, lane = (self.builtin(reg) for reg in ("ctaid.x", "ntid.x", "tid.x"))
        blocks = self.builtin('nctaid.x') if reduce else None
        self.builtin_count = len(self.inputs)
        start = self.emit(self.head, "i32", "Mul", block, threads)
        self.index = self.emit(self.head, "i32", "Add", start, lane)
        self.stride = self.emit(self.head, "i32", "Mul", blocks, threads) if reduce else None
        if reduce:
            # The two loop-carried values acquire their back edges after lowering the maps.
            self.cursor = self.reserve()
            self.total = self.reserve()
        wide = self.emit(self.active, "i64", "ZExt", self.cursor if reduce else self.index)
        self.offset = self.emit(self.active, "i64", "Shl", wide, WORD_SHIFT)

    def reserve(self):
        result = f"%{self.serial}"
        self.serial += 1
        return result

    def emit(self, block, kind, op, *args):
        result = self.reserve()
        block.append(Instruction(result, kind, op, args))
        return result

    def builtin(self, reg):
        slot = len(self.inputs)
        symbol = "ftlc_" + reg.replace(".", "_")
        self.inputs.append(Parameter("unsigned " + symbol, "i32", symbol, reg))
        return self.emit(self.head, "i32", "Arg", f"#{slot}")

    def argument(self, spec, label):
        slot = len(self.inputs)
        param = parameter(f"{spec} {label}", slot - self.builtin_count)
        self.inputs.append(param)
        return self.emit(self.head, param.kind, "Arg", f"#{slot}")

    def indirect_offset(self, label):
        indices = self.argument("unsigned*", label)
        ptr = self.emit(self.active, "i64", "Add", indices, self.offset)
        index = self.emit(self.active, "i64", "Load.i32", ptr)
        return self.emit(self.active, "i64", "Shl", index, WORD_SHIFT)

    def gather(self):
        source = self.argument("float*", "src")
        ptr = self.emit(self.active, "i64", "Add", source, self.indirect_offset("read_index"))
        return self.emit(self.active, "f32", "Load.sf32", ptr)

    def append(self, stage, number, previous):
        incoming = stage.params[0].symbol
        if previous is not None and (stage.params[0].spec != "float*" or incoming not in stage.loads.values()):
            raise ValueError("the first argument must read the preceding result")
        values = {}
        for param in stage.params:
            if param.symbol == stage.output:
                continue
            if previous is not None and param.symbol == incoming:
                values[incoming] = previous
                continue
            value = self.argument(param.spec, f"s{number}_{param.name}")
            if param.spec == "float*" and param.symbol in stage.loads.values():
                addr = self.emit(self.active, "i64", "Add", value, self.offset)
                value = self.emit(self.active, "f32", "Load.sf32", addr)
            values[param.symbol] = value

        bindings = {reg: values[key] for reg, key in stage.loads.items()}

        def resolve(operand):
            if operand.startswith("%"):
                return bindings[operand]
            return operand

        for inst in stage.operations:
            args = list(inst.args)
            if inst.op == "Call":
                function_name, first = args[0].split()
                args = [function_name + " " + resolve(first), *map(resolve, args[1:])]
            else:
                args = list(map(resolve, args))
            bindings[inst.result] = self.emit(self.active, "f32", inst.op, *args)
        return resolve(stage.result)

    def finish(self, name, result, scatter=False):
        offset = self.indirect_offset("write_index") if scatter else self.offset
        output = self.argument("float*", "dst")
        count = self.argument("unsigned", "n")
        live = self.emit(self.head, "i32", "Ult", self.index, count)
        self.head.append(Instruction("", "", "CondBr", (live, "b1", "b2")))
        if self.stride:
            return self.reduction(name, output, count, result)
        addr = self.emit(self.active, "i64", "Add", output, offset)
        self.active.append(Instruction("", "", "Store.f32", (addr, result)))
        self.active.append(Instruction("", "", "Br", ("b2",)))
        blocks = dict(b0=self.head, b1=self.active, b2=[Instruction("", "", "Ret", ())])
        kernel = Kernel(name, tuple(self.inputs), "")
        return kernel, KernelBody(blocks, kernel.inputs)

    def reduction(self, name, output, count, value):
        """Keep the original lane-to-index mapping, order and zero writes by idle lanes."""
        total = self.emit(self.active, "f32", "FAdd", self.total, value)
        step = self.emit(self.active, "i32", "Add", self.cursor, self.stride)
        again = self.emit(self.active, "i32", "Ult", step, count)
        self.active.append(Instruction("", "", "CondBr", (again, "b1", "b2")))
        loop = [
            Instruction(self.cursor, "i32", "Phi", (f"[b0: {self.index}]", f"[b1: {step}]")),
            Instruction(self.total, "f32", "Phi", ("[b0: 0]", f"[b1: {total}]")),
            *self.active,
        ]
        done = []
        result = self.emit(done, "f32", "Phi", "[b0: 0]", f"[b1: {total}]")
        index = self.emit(done, "i64", "ZExt", self.index)
        offset = self.emit(done, "i64", "Shl", index, WORD_SHIFT)
        addr = self.emit(done, "i64", "Add", output, offset)
        done.append(Instruction("", "", "Store.f32", (addr, result)))
        done.append(Instruction("", "", "Ret", ()))
        kernel = Kernel(name, tuple(self.inputs), "")
        return kernel, KernelBody(dict(b0=self.head, b1=loop, b2=done), kernel.inputs)


def indexed_rule(*effects):
    return Pattern(dict(src="float*", index="unsigned*", dst="float*", count="unsigned"),
                   dict(entry=Block(below(INDEX, "count", ("copy",))), copy=Block(effects=effects)))


LOOKUP = ("slot", ("i64", "Load.i32", address("index", INDEX)))
GATHER = indexed_rule(LOOKUP, read("x", "src", "slot", wide=True), write("dst", INDEX, "x"))
SCATTER = indexed_rule(read("x", "src", INDEX), LOOKUP, write("dst", "slot", "x", wide=True))


def matches(kernel, ir, rule):
    if kernel is None:
        return False
    params = [p for p in kernel.inputs if not p.builtin]
    if [p.spec for p in params] != list(rule.parameters.values()):
        return False
    body = KernelBody(parse_blocks(function(ir, kernel.signature)), kernel.inputs)
    roles = rule.bind(body)
    return bool(roles and [roles[k] for k in rule.parameters] == [p.symbol for p in params])


def fuse(ir, kernels, requests):
    available = {k.name: k for k in kernels}
    occupied = set(available)
    checked = {}
    for request in requests:
        name, _, items = request.partition("=")
        stages = items.split(",")
        if (not re.fullmatch(IDENTIFIER, name) or name in occupied or name == "main"
                or name.startswith("ftlc_") or len(stages) < MIN_STAGES):
            raise ValueError(f"invalid or duplicate fusion request {request}")
        occupied.add(name)
        last = available.get(stages[-1])
        reduce = matches(last, ir, STRIDED_SUM)
        scatter = matches(last, ir, SCATTER)
        normalize = matches(last, ir, NORMALIZE_EXP)
        if reduce or scatter or normalize:
            stages.pop()
        pipeline = Pipeline(reduce)
        result = None
        for number, key in enumerate(stages):
            if key not in available:
                raise ValueError(f"unknown fusion stage {key!r}")
            if number == 0 and matches(available[key], ir, GATHER):
                result = pipeline.gather()
                continue
            try:
                if key not in checked:
                    checked[key] = inspect_stage(available[key], ir)
                result = pipeline.append(checked[key], number, result)
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"cannot fuse {key}: {exc}") from exc
        if normalize:
            from .normalize import NormalizedBody
            body = NormalizedBody(pipeline, result)
            yield Kernel(name, body.inputs, ""), body
        else:
            yield pipeline.finish(name, result, scatter)

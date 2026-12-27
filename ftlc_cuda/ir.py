"""Read FTLC 0.4.26 text IR and lower scalar instructions to PTX."""

import re
from collections import defaultdict
from dataclasses import dataclass

from .intrinsics import f32, f64, intrinsic


TERMINATORS = {"Br", "CondBr", "Ret"}


@dataclass(frozen=True)
class Instruction:
    result: str
    kind: str
    op: str
    args: tuple[str, ...]


def function(ir, signature):
    match = re.search(r"^func " + re.escape(signature) + r" \{\n(.*?)^\}", ir, re.M | re.S)
    if not match:
        raise ValueError(f"missing FTLC function {signature}")
    return match[1]


def parse_blocks(body):
    blocks = {}
    for raw in body.splitlines():
        line = raw.partition(";")[0].strip()
        if not line:
            continue
        if re.fullmatch(r"b\d+:", line):
            label = line[:-1]
            if label in blocks:
                raise ValueError(f"duplicate block {label}")
            blocks[label] = []
            continue
        match = re.fullmatch(r"(?:(%\d+):(\w+) = )?([\w.]+)(?:!t\d+)?(?: (.*))?", line)
        if not match or not blocks or (blocks[label] and blocks[label][-1].op in TERMINATORS):
            raise ValueError(f"unsupported IR line {line!r}")
        result, kind, op, operands = match.groups("")
        args = tuple(operands.split(", ")) if operands else ()
        blocks[label].append(Instruction(result, kind, op, args))
    if not blocks or any(not b or b[-1].op not in TERMINATORS for b in blocks.values()):
        raise ValueError("empty or unterminated FTLC block")
    return blocks


class KernelBody:
    """Translate one scalar control-flow graph, with parallel copies on each phi edge."""
    types = {"i32": "u32", "i64": "u64", "f32": "f32", "f64": "f64"}
    arithmetic = {"FMul": "mul.rn.f32", "FSub": "sub.rn.f32", "FAdd": "add.rn.f32",
                  "FMax": "max.f32", "FMin": "min.f32", "FDiv": "div.rn.f32"}
    comparisons = {"Eq": "eq", "Ne": "ne", "Uge": "ge", "Ult": "lt", "Ule": "le", "Ugt": "gt",
                   "Slt": "lt", "Sgt": "gt", "Sle": "le", "Sge": "ge",
                   "FLe": "le", "FGt": "gt", "FGe": "ge",
                   "FLt": "lt", "FNe": "neu", "FEq": "eq"}
    loads = {"Load.i8": "u8", "Load.i16": "u16", "Load.i32": "u32", "Load.i64": "u64", "Load.si32": "u32", "Load.si64": "u64",
             "Load.sf32": "f32", "Load.sf64": "f64"}

    def __init__(self, blocks, inputs):
        self.inputs = inputs
        self.scratch = {}
        self.blocks = blocks
        self.kinds = {}
        self.shared = {}
        self.moves = defaultdict(list)
        self.predecessors = defaultdict(set)
        for label, block in blocks.items():
            terminator = block[-1]
            if terminator.op == "Br":
                destination, = terminator.args
                self.predecessors[destination].add(label)
            elif terminator.op == "CondBr":
                _, yes, no = terminator.args
                if yes == no:
                    raise ValueError("branch with duplicate successors")
                self.predecessors[yes].add(label)
                self.predecessors[no].add(label)
        for label, block in blocks.items():
            for inst in block:
                if inst.result:
                    if inst.kind not in self.types or inst.result in self.kinds:
                        raise ValueError(f"invalid SSA definition {inst}")
                    self.kinds[inst.result] = inst.kind
                if inst.op == "Phi":
                    self.phi(label, inst)

    def phi(self, label, inst):
        trivial = len(inst.args) == 1 and label not in self.predecessors[label]
        if not trivial and len(inst.args) < 2:
            raise ValueError(f"expected a merge with at least two predecessors {inst}")
        incoming = self.predecessors[label].copy()
        for arg in inst.args:
            match = re.fullmatch(r"\[(b\d+): (.+)\]", arg)
            if not match or match[1] not in incoming:
                raise ValueError(f"invalid phi {inst}")
            incoming.remove(match[1])
            self.moves[match[1], label].append((inst.result, inst.kind, match[2]))
        if incoming:
            raise ValueError(f"missing phi predecessor {incoming}")

    def value(self, arg, kind):
        if arg.startswith("%"):
            if self.kinds.get(arg) != kind:
                raise ValueError(f"unexpected register {arg} for {kind}")
            return "%v" + arg[1:]
        if kind in ("f32", "f64"):
            return f32(arg) if kind == "f32" else f64(arg)
        return str(int(arg))

    def edge(self, src, dst, guard=""):
        if dst not in self.blocks:
            raise ValueError(f"unknown block {dst}")
        moves = self.moves[src, dst]
        destinations = {result for result, _, _ in moves}
        # A loop back edge can swap variables. Save any source overwritten on the same edge.
        sources = {}
        for _, kind, operand in moves:
            if operand in destinations and operand not in sources:
                temp = "%copy" + operand[1:]
                self.scratch[temp] = self.types[kind]
                sources[operand] = temp
                yield f"{guard}mov.{self.types[kind]} {temp}, {self.value(operand, kind)};"
        for result, kind, operand in moves:
            source = sources.get(operand) or self.value(operand, kind)
            yield f"{guard}mov.{self.types[kind]} {self.value(result, kind)}, {source};"
        yield f"{guard}bra {dst};"

    def emit(self, label, inst):
        op, args, ty = inst.op, inst.args, inst.kind
        dst = "%v" + inst.result[1:]
        if op == "Arg":
            match = re.fullmatch(r"#(\d+)", args[0])
            if not match or len(args) != 1 or int(match[1]) >= len(self.inputs):
                raise ValueError(f"unexpected parameter {inst}")
            param = self.inputs[int(match[1])]
            if param.kind != ty:
                raise ValueError(f"wrong parameter type {inst}")
            if param.shared_bytes:
                self.shared[inst.result] = "f32" if "float" in param.declaration.split() else "i32"
                yield f"mov.u64 {dst}, {param.symbol};"
            elif param.builtin:
                yield f"mov.u32 {dst}, %{param.builtin};"
            else:
                yield f"ld.param.{self.types[ty]} {dst}, [{param.symbol}];"
        elif op == "Syscall" and len(args) in (2, 3) and args[0] == "0" and args[1] in self.shared:
            # Only volatile accesses to a proven tile address are accepted here.
            kind = self.shared[args[1]]
            addr = self.value(args[1], "i64")
            if len(args) == 2 and ty == kind:
                yield f"ld.shared.{self.types[kind]} {dst}, [{addr}];"
            elif len(args) == 3 and ty == "i64":
                yield f"st.shared.{self.types[kind]} [{addr}], {self.value(args[2], kind)};"
            else:
                raise ValueError(f"unsupported shared access {inst}")
        elif op in self.loads:
            addr, = args
            width = self.loads[op]
            # A widened index is still a four-byte load. Preserve the sign for signed indices.
            if width == "u32" and ty == "i64":
                sign = "s" if op == "Load.si32" else "u"
                self.scratch["%index32"] = "u32"
                yield f"ld.global.u32 %index32, [{self.value(addr, 'i64')}];"
                yield f"cvt.{sign}64.{sign}32 {dst}, %index32;"
                return
            # FTLC can fold a widening conversion into a single-precision load.
            promote = width == "f32" and ty == "f64"
            expected = {"u8": "i32", "u16": "i32", "u32": "i32", "u64": "i64", "f32": "f32", "f64": "f64"}
            if not promote and expected[width] != ty:
                raise ValueError(f"unsupported load type {inst}")
            load_dst = "%loaded" if promote else dst
            yield f"ld.global.{width} {load_dst}, [{self.value(addr, 'i64')}];"
            if promote:
                self.scratch[load_dst] = "f32"
                yield f"cvt.f64.f32 {dst}, {load_dst};"
        elif op == "Store.i16":
            address, val = args
            yield f"st.global.u16 [{self.value(address, 'i64')}], {self.value(val, 'i32')};"
        elif op in {"Store.f32", "Store.f64", "Store.i32", "Store.i64"}:
            address, val = args
            kind = op.split(".")[1]
            yield f"st.global.{self.types[kind]} [{self.value(address, 'i64')}], {self.value(val, kind)};"
        elif op in {"ZExt", "SExt"} and ty == "i64":
            sign = "s" if op == "SExt" else "u"
            yield f"cvt.{sign}64.{sign}32 {dst}, {self.value(args[0], 'i32')};"
        elif op in {"UIToF", "SIToF"} and ty in {"f32", "f64"}:
            src = self.kinds.get(args[0])
            if src not in {"i32", "i64"}:
                raise ValueError(f"ambiguous conversion {inst}")
            sign = "s" if op == "SIToF" else "u"
            yield f"cvt.rn.{ty}.{sign}{src[1:]} {dst}, {self.value(args[0], src)};"
        elif op == "FExt" and ty == "f64":
            yield f"cvt.f64.f32 {dst}, {self.value(args[0], 'f32')};"
        elif op == "FTrunc" and ty == "f32":
            yield f"cvt.rn.f32.f64 {dst}, {self.value(args[0], 'f64')};"
        elif op in self.arithmetic or op in {"Add", "Sub", "Mul", "And", "Or", "Xor", "Shl", "Shr", "UDiv", "URem"}:
            left, right = args
            shared = [self.shared[a] for a in args if a in self.shared]
            if shared:
                if op != "Add" or ty != "i64" or len(shared) != 1:
                    raise ValueError(f"unsupported shared address operation {inst}")
                self.shared[inst.result] = shared[0]
            width = self.types[ty]
            if op in self.arithmetic and ty in ("f32", "f64"):
                opcode = self.arithmetic[op].replace("f32", ty)
            elif ty in ("i32", "i64") and op not in self.arithmetic:
                suffix = "b" + ty[1:] if op in {"And", "Or", "Xor", "Shl"} else width
                opcode = {"Mul": "mul.lo", "UDiv": "div", "URem": "rem"}.get(op, op.lower()) + "." + suffix
            else:
                raise ValueError(f"bad arithmetic type {inst}")
            rhs = self.value(right, "i32" if op in {"Shl", "Shr"} else ty)
            yield f"{opcode} {dst}, {self.value(left, ty)}, {rhs};"
        elif op == "FNeg" and ty in {"f32", "f64"}:
            yield f"neg.{ty} {dst}, {self.value(args[0], ty)};"
        elif op == "FAbs" and ty == "f32":
            value, = args
            yield f"abs.f32 {dst}, {self.value(value, ty)};"
        elif op == "Select":
            cond, yes, no = args
            yield f"setp.ne.u32 %cond, {self.value(cond, 'i32')}, 0;"
            yield f"selp.{self.types[ty]} {dst}, {self.value(yes, ty)}, {self.value(no, ty)}, %cond;"
        elif op in self.comparisons:
            left, right = args
            kind = self.kinds.get(left, self.kinds.get(right))
            if not kind or kind.startswith("f") != op.startswith("F"):
                raise ValueError(f"ambiguous comparison type {inst}")
            suffix = "s" + kind[1:] if op.startswith("S") else self.types[kind]
            yield (f"setp.{self.comparisons[op]}.{suffix} %cond, "
                   f"{self.value(left, kind)}, {self.value(right, kind)};")
            yield f"selp.u32 {dst}, 1, 0, %cond;"
        elif op == "Call":
            if not inst.result:
                raise ValueError(f"unsupported void call {inst}")
            yield from intrinsic(inst, dst, self.value, self.scratch)
        elif op == "CondBr":
            condition, yes, no = args
            yield f"setp.ne.u32 %cond, {self.value(condition, 'i32')}, 0;"
            yield from self.edge(label, yes, "@%cond ")
            yield from self.edge(label, no)
        elif op == "Br":
            yield from self.edge(label, args[0])
        elif op == "Ret" and not args:
            yield "ret;"
        elif op != "Phi":
            raise ValueError(f"unsupported FTLC IR instruction {inst}")

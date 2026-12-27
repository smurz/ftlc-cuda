"""Match a closed, typed dataflow rule against an FTLC control-flow graph.

Rules name phi results and ordered effects. Other values are expression trees
rooted at those names, hardware registers, literals or typed ABI parameters.
Only the rule is traversed recursively, never an unbounded input expression.
"""

from collections import Counter
from dataclasses import dataclass

# Only these operations may move across blocks or disappear when unused.
PURE = {"Arg", "Add", "Mul", "Sub", "Shl", "ZExt", "SExt", "FAdd", "FMul", "FDiv",
        "FSub", "Ult", "Uge", "Ugt", "Ule", "Slt", "Sge", "Sgt", "Sle"}


@dataclass(frozen=True)
class Branch:
    condition: tuple
    yes: tuple
    no: tuple


@dataclass(frozen=True)
class Block:
    # Each outgoing edge supplies values for the destination's phi slots in order.
    end: Branch | tuple = ()
    phis: tuple = ()
    effects: tuple = ()


@dataclass(frozen=True)
class Pattern:
    parameters: dict
    blocks: dict
    shared: bool = False

    def bind(self, body):
        params = [p for p in body.inputs if not p.builtin]
        shared = [p for p in body.inputs if p.shared_bytes]
        if len(shared) != int(self.shared) or (shared and shared[0].spec != "float*"):
            return
        if Counter(p.spec for p in params) != Counter(self.parameters.values()):
            return
        match = Matcher(body, self)
        if match.complete() and len(set(match.args.values())) == len(params):
            return {role: match.args[role] for role in self.parameters}


class Matcher:
    def __init__(self, body, rule):
        self.body = body
        self.rule = rule
        self.args = {}
        self.values = {}
        self.defs = {i.result: i for block in body.blocks.values() for i in block if i.result}
        self.events = {label: [i for i in block[:-1] if i.op not in PURE]
                       for label, block in body.blocks.items()}
        self.visited = set()
        self.labels = {}

    def value(self, operand, expected):
        if isinstance(expected, str):
            if expected in self.values:
                return self.values[expected] == operand
            if not operand.startswith("%"):
                return operand == expected
            inst = self.defs[operand]
            if inst.op != "Arg":
                return False
            param = self.body.inputs[int(inst.args[0][1:])]
            if param.builtin:
                return expected == param.builtin
            return (self.rule.parameters.get(expected) == param.spec
                    and self.args.setdefault(expected, param.symbol) == param.symbol)
        inst = self.defs.get(operand)
        return inst is not None and inst.op in PURE and self.operation(inst, expected)

    def operands(self, actual, expected):
        return len(actual) == len(expected) and all(
            self.value(arg, term) for arg, term in zip(actual, expected))

    def operation(self, inst, expected):
        kind, op, *terms = expected
        if (inst.kind, inst.op) != (kind, op):
            return False
        actual = inst.args
        if op == "Call":
            callee, first = actual[0].split()
            if callee != terms.pop(0):
                return False
            actual = (first, *actual[1:])
        if op not in ("Add", "Mul"):
            return self.operands(actual, terms)
        # Integer addition and multiplication commute. Never reorder FP inputs.
        saved = self.args.copy()
        if self.operands(actual, terms):
            return True
        self.args = saved
        return self.operands(actual[::-1], terms)

    def branch(self, term, expected):
        if term.op != "CondBr":
            return
        predicate, yes, no = term.args
        test = self.defs.get(predicate)
        if not test or test.kind != "i32" or test.op not in PURE:
            return
        op, left, right = expected.condition
        if test.op[0] != op[0]:
            return
        # Signed and unsigned integer relations are total. Normalize to '<'.
        relation = test.op[1:]
        if relation in ("ge", "le"):
            yes, no = no, yes
        if relation in ("gt", "le"):
            left, right = right, left
        if relation in ("lt", "ge", "gt", "le") and self.operands(test.args, (left, right)):
            return [(yes, expected.yes), (no, expected.no)]

    def effect(self, remaining, expected):
        # Only consecutive ordinary global reads may exchange positions.
        # The rule still checks each address and every use of the result.
        for index, inst in enumerate(remaining):
            if index and not inst.op.startswith("Load."):
                break
            saved = self.args.copy()
            if self.operation(inst, expected):
                return remaining.pop(index)
            self.args = saved
            if not inst.op.startswith("Load."):
                break

    def block(self, label, rule):
        events = self.events[label]
        if len(events) != len(rule.phis) + len(rule.effects):
            return
        for inst, (kind, name) in zip(events, rule.phis):
            if inst.op != "Phi" or inst.kind != kind:
                return
            self.values[name] = inst.result
        remaining = events[len(rule.phis):]
        for name, operation in rule.effects:
            inst = self.effect(remaining, operation)
            if inst is None:
                return
            if name:
                self.values[name] = inst.result
        term = self.body.blocks[label][-1]
        if isinstance(rule.end, Branch):
            return self.branch(term, rule.end)
        if term.op == "Br":
            return [(term.args[0], rule.end)]
        if not rule.end and term.op == "Ret" and not term.args:
            return []

    def complete(self):
        pending = [(None, next(iter(self.body.blocks)), ("entry",))]
        while pending:
            src, label, edge = pending.pop()
            # Bypass forwarding branches, retaining the real predecessor for phi copies.
            seen = set()
            while not self.events[label] and self.body.blocks[label][-1].op == "Br":
                if label in seen:
                    return False
                seen.add(label)
                self.visited.add(label)
                src, label = label, self.body.blocks[label][-1].args[0]
            moves = self.body.moves.get((src, label), ())
            if not self.operands([v for _, _, v in moves], edge[1:]):
                return False
            self.visited.add(label)
            if not edge:
                # Multiple early returns and one common exit are interchangeable.
                term = self.body.blocks[label][-1]
                if self.events[label] or term.op != "Ret" or term.args:
                    return False
                continue
            name = edge[0]
            if name in self.labels:
                if self.labels[name] != label:
                    return False
                continue
            if label in self.labels.values():
                return False
            self.labels[name] = label
            outgoing = self.block(label, self.rule.blocks[name])
            if outgoing is None:
                return False
            pending.extend((label, target, args) for target, args in outgoing)
        return self.visited == self.body.blocks.keys() and self.labels.keys() == self.rule.blocks.keys()

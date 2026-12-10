"""A tiny infix language for the pixel VM.

Expressions, `let`, assignment, `if/else`, `while`, and built-in maths compile
to the VM's stack bytecode. Variables live in the per-pixel scratch memory.
"""
from __future__ import annotations

import re

from simdvm import (
    PUSHI, PUSHX, PUSHY, PUSHT, ADD, SUB, MUL, DIV, SIN, COS, ABS, SQRT, FRC,
    DUP, OUT, JMP, JZ, LOAD, STORE, LT, GT, EQ, TLOAD, TOUT, CALL, RET,
    MIN, MAX, CLAMP, MIX, LOADD, STORED, assemble,
)

_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_][A-Za-z0-9_]*)|(==|<=|>=|[+\-*/(){};,=\[\]<>]))")


def tokenize(src: str):
    pos = 0
    out = []
    while pos < len(src):
        if src[pos] == "#":
            nl = src.find("\n", pos)
            pos = len(src) if nl < 0 else nl + 1
            continue
        m = _TOKEN.match(src, pos)
        if not m:
            if src[pos:].strip() == "":
                break
            raise SyntaxError(f"unexpected character {src[pos]!r}")
        pos = m.end()
        if m.group(1):
            out.append(("num", float(m.group(1))))
        elif m.group(2):
            out.append(("id", m.group(2)))
        else:
            out.append(("op", m.group(3)))
    out.append(("eof", None))
    return out


class Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i]

    def take(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def expect(self, value):
        tok = self.take()
        if tok[1] != value:
            raise SyntaxError(f"expected {value!r}, got {tok[1]!r}")
        return tok

    def program(self):
        stmts = []
        while self.peek()[0] != "eof":
            stmts.append(self.statement())
        return stmts

    def block(self):
        self.expect("{")
        body = []
        while self.peek()[1] != "}":
            body.append(self.statement())
        self.expect("}")
        return body

    def statement(self):
        tok = self.peek()
        if tok == ("id", "let"):
            self.take()
            name = self.take()[1]
            if self.peek() == ("op", "["):
                self.take()
                size = int(self.take()[1])
                self.expect("]")
                self.expect(";")
                return ("letarr", name, size)
            self.expect("=")
            value = self.expr()
            self.expect(";")
            return ("let", name, value)
        if tok == ("id", "if"):
            self.take()
            self.expect("(")
            cond = self.expr()
            self.expect(")")
            then = self.block()
            other = None
            if self.peek() == ("id", "else"):
                self.take()
                if self.peek() == ("id", "if"):
                    other = [self.statement()]
                else:
                    other = self.block()
            return ("if", cond, then, other)
        if tok == ("id", "while"):
            self.take()
            self.expect("(")
            cond = self.expr()
            self.expect(")")
            return ("while", cond, self.block())
        if tok == ("id", "out"):
            self.take()
            value = self.expr()
            self.expect(";")
            return ("out", value)
        if tok == ("id", "store"):
            self.take()
            value = self.expr()
            self.expect(";")
            return ("store", value)
        if tok == ("id", "return"):
            self.take()
            value = self.expr()
            self.expect(";")
            return ("return", value)
        if tok == ("id", "fn"):
            self.take()
            name = self.take()[1]
            self.expect("(")
            params = []
            if self.peek()[1] != ")":
                params.append(self.take()[1])
                while self.peek() == ("op", ","):
                    self.take()
                    params.append(self.take()[1])
            self.expect(")")
            return ("fn", name, params, self.block())
        if tok[0] == "id" and self.t[self.i + 1][1] == "[":
            name = self.take()[1]
            self.take()
            index = self.expr()
            self.expect("]")
            self.expect("=")
            value = self.expr()
            self.expect(";")
            return ("setidx", name, index, value)
        if tok[0] == "id" and self.t[self.i + 1][1] == "=":
            name = self.take()[1]
            self.take()
            value = self.expr()
            self.expect(";")
            return ("assign", name, value)
        value = self.expr()
        self.expect(";")
        return ("expr", value)

    def expr(self):
        left = self.add()
        tok = self.peek()
        if tok[0] == "op" and tok[1] in ("<", ">", "=="):
            self.take()
            return ("cmp", tok[1], left, self.add())
        return left

    def add(self):
        node = self.mul()
        while self.peek()[0] == "op" and self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            node = ("bin", op, node, self.mul())
        return node

    def mul(self):
        node = self.unary()
        while self.peek()[0] == "op" and self.peek()[1] in ("*", "/"):
            op = self.take()[1]
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == ("op", "-"):
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        tok = self.take()
        if tok[0] == "num":
            return ("num", tok[1])
        if tok[0] == "id":
            name = tok[1]
            if self.peek() == ("op", "("):
                self.take()
                args = []
                if self.peek()[1] != ")":
                    args.append(self.expr())
                    while self.peek() == ("op", ","):
                        self.take()
                        args.append(self.expr())
                self.expect(")")
                return ("call", name, args)
            if self.peek() == ("op", "["):
                self.take()
                index = self.expr()
                self.expect("]")
                return ("index", name, index)
            return ("var", name)
        if tok == ("op", "("):
            node = self.expr()
            self.expect(")")
            return node
        raise SyntaxError(f"unexpected token {tok[1]!r}")


class Compiler:
    def __init__(self):
        self.code = []
        self.consts = []
        self.slots = {}
        self.nslots = 0
        self.prefix = ""
        self.arrays = {}
        self.fn_labels = {}
        self.fn_calls = []

    def emit(self, op, a=0):
        self.code.append([op, a])
        return len(self.code) - 1

    def pushi(self, value):
        self.consts.append(float(value))
        self.emit(PUSHI, len(self.consts) - 1)

    def alloc(self, count):
        base = self.nslots
        if base + count > 16:
            raise SyntaxError("out of scratch slots")
        self.nslots += count
        return base

    def slot(self, name):
        name = self.prefix + name
        if name not in self.slots:
            if self.nslots >= 16:
                raise SyntaxError("out of variable slots")
            self.slots[name] = self.nslots
            self.nslots += 1
        return self.slots[name]

    def expr(self, node):
        kind = node[0]
        if kind == "num":
            self.pushi(node[1])
        elif kind == "index":
            base, size = self.arrays[node[1]]
            self.pushi(base)
            self.expr(node[2])
            self.emit(ADD)
            self.emit(LOADD)
        elif kind == "var":
            name = node[1]
            if name == "x":
                self.emit(PUSHX)
            elif name == "y":
                self.emit(PUSHY)
            elif name == "t":
                self.emit(PUSHT)
            else:
                self.emit(LOAD, self.slot(name))
        elif kind == "bin":
            self.expr(node[2])
            self.expr(node[3])
            self.emit({"+": ADD, "-": SUB, "*": MUL, "/": DIV}[node[1]])
        elif kind == "cmp":
            self.expr(node[2])
            self.expr(node[3])
            self.emit({"<": LT, ">": GT, "==": EQ}[node[1]])
        elif kind == "neg":
            self.pushi(0.0)
            self.expr(node[1])
            self.emit(SUB)
        elif kind == "call":
            name, args = node[1], node[2]
            unary = {"sin": SIN, "cos": COS, "abs": ABS, "sqrt": SQRT, "fract": FRC}
            binary = {"min": MIN, "max": MAX}
            ternary = {"clamp": CLAMP, "mix": MIX}
            if name == "tensor" and len(args) == 1:
                self.expr(args[0])
                self.emit(TLOAD)
            elif name in unary and len(args) == 1:
                self.expr(args[0])
                self.emit(unary[name])
            elif name in binary and len(args) == 2:
                self.expr(args[0])
                self.expr(args[1])
                self.emit(binary[name])
            elif name in ternary and len(args) == 3:
                self.expr(args[0])
                self.expr(args[1])
                self.expr(args[2])
                self.emit(ternary[name])
            else:
                for arg in args:
                    self.expr(arg)
                self.emit(CALL, 0)
                self.fn_calls.append((len(self.code) - 1, name))
        else:
            raise SyntaxError(f"bad expression {kind}")

    def block(self, stmts):
        for stmt in stmts:
            self.stmt(stmt)

    def stmt(self, node):
        kind = node[0]
        if kind == "let":
            self.expr(node[2])
            self.emit(STORE, self.slot(node[1]))
        elif kind == "letarr":
            self.arrays[node[1]] = (self.alloc(node[2]), node[2])
        elif kind == "setidx":
            base, _size = self.arrays[node[1]]
            self.pushi(base)
            self.expr(node[2])
            self.emit(ADD)
            self.expr(node[3])
            self.emit(STORED)
        elif kind == "assign":
            self.expr(node[2])
            self.emit(STORE, self.slot(node[1]))
        elif kind == "out":
            self.expr(node[1])
            self.emit(OUT)
        elif kind == "expr":
            self.expr(node[1])
        elif kind == "store":
            self.expr(node[1])
            self.emit(TOUT)
        elif kind == "return":
            self.expr(node[1])
            self.emit(RET)
        elif kind == "if":
            self.expr(node[1])
            jz = self.emit(JZ, 0)
            self.block(node[2])
            if node[3] is not None:
                end = self.emit(JMP, 0)
                self.code[jz][1] = len(self.code)
                self.block(node[3])
                self.code[end][1] = len(self.code)
            else:
                self.code[jz][1] = len(self.code)
        elif kind == "while":
            start = len(self.code)
            self.expr(node[1])
            jz = self.emit(JZ, 0)
            self.block(node[2])
            self.emit(JMP, start)
            self.code[jz][1] = len(self.code)
        else:
            raise SyntaxError(f"bad statement {kind}")


def compile_source(src: str):
    stmts = Parser(tokenize(src)).program()
    fns = [s for s in stmts if s[0] == "fn"]
    main = [s for s in stmts if s[0] != "fn"]
    comp = Compiler()
    comp.block(main)
    if not any(op == OUT for op, _ in comp.code):
        comp.emit(OUT)
    for _kind, name, params, body in fns:
        comp.fn_labels[name] = len(comp.code)
        comp.prefix = name + "."
        for param in reversed(params):
            comp.emit(STORE, comp.slot(param))
        comp.block(body)
        comp.pushi(0.0)
        comp.emit(RET)
        comp.prefix = ""
    for idx, name in comp.fn_calls:
        if name not in comp.fn_labels:
            raise SyntaxError(f"unknown function {name}")
        comp.code[idx][1] = comp.fn_labels[name]
    return assemble([(op, a) for op, a in comp.code], comp.consts)


SAMPLE = """# plasma in vkos
let fx = x * 18.0;
let fy = y * 14.0;
let a = sin(fx + t);
let b = sin(fy - t);
out a + b * 0.5;
"""

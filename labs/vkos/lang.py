"""A tiny infix language for the pixel VM.

Expressions, `let`, assignment, `if/else`, `while`, and built-in maths compile
to the VM's stack bytecode. Variables live in the per-pixel scratch memory.
"""
from __future__ import annotations

import re

from simdvm import (
    PUSHI, PUSHX, PUSHY, PUSHT, ADD, SUB, MUL, DIV, SIN, COS, ABS, SQRT, FRC,
    DUP, OUT, JMP, JZ, LOAD, STORE, LT, GT, EQ, TLOAD, assemble,
)

_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_][A-Za-z0-9_]*)|(==|<=|>=|[+\-*/(){};,=<>]))")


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

    def emit(self, op, a=0):
        self.code.append([op, a])
        return len(self.code) - 1

    def pushi(self, value):
        self.consts.append(float(value))
        self.emit(PUSHI, len(self.consts) - 1)

    def slot(self, name):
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
            if len(args) != 1:
                raise SyntaxError(f"{name} takes one argument")
            self.expr(args[0])
            if name == "tensor":
                self.emit(TLOAD)
                return
            op = {"sin": SIN, "cos": COS, "abs": ABS, "sqrt": SQRT, "fract": FRC}.get(name)
            if op is None:
                raise SyntaxError(f"unknown function {name}")
            self.emit(op)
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
        elif kind == "assign":
            self.expr(node[2])
            self.emit(STORE, self.slot(node[1]))
        elif kind == "out":
            self.expr(node[1])
            self.emit(OUT)
        elif kind == "expr":
            self.expr(node[1])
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
    comp = Compiler()
    comp.block(stmts)
    if not any(op == OUT for op, _ in comp.code):
        comp.emit(OUT)
    return assemble([(op, a) for op, a in comp.code], comp.consts)


SAMPLE = """# plasma in vkos
let fx = x * 18.0;
let fy = y * 14.0;
let a = sin(fx + t);
let b = sin(fy - t);
out a + b * 0.5;
"""

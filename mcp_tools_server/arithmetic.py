"""Bounded arithmetic for the workshop calculator, including percentage expressions."""
import ast
import math
import operator


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
          ast.Pow: operator.pow}
FUNCTIONS = {"min": min, "max": max, "abs": abs, "round": round, "pow": operator.pow}


def calculate(expression):
    if len(expression) > 256:
        raise ValueError("Expression too long")

    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            value = apply(BINARY[type(node.op)], [number(node.left), number(node.right)])
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in FUNCTIONS and not node.keywords):
            value = apply(FUNCTIONS[node.func.id], [number(item) for item in node.args])
        else:
            raise ValueError("Use numbers and arithmetic operators")
        if type(value) not in (int, float) or abs(value) > 1e30 or not math.isfinite(value):
            raise ValueError("Result out of range")
        return value

    def apply(fn, args):
        if fn is operator.pow and (len(args) != 2 or abs(args[1]) > 100):
            raise ValueError("Exponent out of range")
        return fn(*args)

    return number(ast.parse(expression.strip(), mode="eval").body)

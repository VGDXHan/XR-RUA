"""Split an append-only JSON tool stream at unambiguous Python boundaries."""

import ast
import json
import re
from dataclasses import dataclass

from ..view_selection import select_views


@dataclass(frozen=True)
class Unit:
    line: int
    code: str
    intent: str


def preview_code(raw):
    """Decode the visible part of a streamed argument, never used for execution."""
    match = re.search(r'"code"\s*:\s*"((?:[^"\\]|\\(?:u[0-9a-fA-F]{4}|["\\/bfnrt]))*)', raw)
    if not match:
        return ""
    try:
        code = json.loads('"' + match[1] + '"')
        code.encode()
        return code
    except ValueError:
        return ""  # a Unicode surrogate pair can span two deltas


def complete_lines(raw):
    """Decode complete lines of code, with an optional preceding views field.

    An escaped backslash before the letter n is not a line boundary. Once the
    argument envelope closes, defer any outstanding tail to final validation.
    """
    if len(raw) > 100000:
        return ""
    start = re.match(r'^\s*\{\s*(?:"views"\s*:\s*(\[[^\]]*\])\s*,\s*)?"code"\s*:\s*"', raw)
    if not start:
        return ""
    if start[1]:
        try:
            select_views(json.loads(start[1]))
        except (ValueError, RecursionError):
            return ""
    end = 0
    for match in re.finditer(r'\\.|"', raw[start.end() :]):
        if match[0] == '"':
            return ""
        if match[0] == r"\n":
            end = start.end() + match.end()
    if not end:
        return ""
    try:
        code = json.loads(raw[:end] + '"}')["code"]
        code.encode()
        return code
    except (ValueError, UnicodeError):
        return ""


def split(code, *, final):
    """Defer compound statements and all their successors until the full AST is valid."""
    tree = ast.parse(code)
    compile(tree, "<turn>", "exec")
    units = []
    lines = code.splitlines()
    start = 0
    for node in tree.body:
        if not final and not isinstance(
            node, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Assert)
        ):
            break
        line = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        text = ast.get_source_segment(code, node)
        if line != node.lineno:
            text = "\n".join(lines[line - 1 : node.lineno - 1]) + "\n" + text
        intent = ""
        for part in reversed(lines[start : line - 1]):
            if part.lstrip().startswith("#"):
                intent = re.sub(r"^#\s*(?:T\d+\.S\d+\s*)?", "", part.strip())[:160]
                break
        units.append(Unit(line, text, intent))
        start = node.end_lineno
    return units

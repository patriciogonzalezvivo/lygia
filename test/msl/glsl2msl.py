#!/usr/bin/env python3
"""
First-pass GLSL -> MSL converter for LYGIA files, following the porting
methodology in README_METAL.md. The output still needs review, and must be
verified with test/msl/compile.sh.

usage: test/msl/glsl2msl.py [-o OUT] [--force] path/to/file.glsl [...]
       writes path/to/file.msl by default; use -o - to print to stdout
"""

import re
import sys
from pathlib import Path

COMMENT_RE = re.compile(r'(//[^\n]*|/\*[\s\S]*?\*/)')
PARAM_TOK_RE = re.compile(r'[A-Za-z_]\w*(?:<[^>]+>)?|\[[^\]]*\]|[&*]')
PRECISION_QUALS = {'highp', 'mediump', 'lowp'}
ADDR_SPACES = {'thread', 'device', 'constant', 'threadgroup'}
TYPE_SPEC_WORDS = {'unsigned', 'signed', 'struct', 'class', 'enum'}

# Applied in code and /* */ doc headers; // comments are left untouched.
TYPES = [
    (r'\bmat([234])\b', r'float\1x\1'),
    (r'\bvec([234])\b', r'float\1'),
    (r'\bivec([234])\b', r'int\1'),
    (r'\buvec([234])\b', r'uint\1'),
    (r'\bbvec([234])\b', r'bool\1'),
]


def _mask_comments(src: str) -> str:
    return COMMENT_RE.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), src)


def _replace_atan2(src: str) -> str:
    """Rename two-argument atan(y, x) calls to atan2(y, x), across lines and nested parens."""
    masked = _mask_comments(src)
    n = len(masked)
    positions = []
    for m in re.finditer(r'\batan\s*\(', masked):
        depth = 1
        j = m.end()
        has_top_comma = False
        while j < n and depth > 0:
            ch = masked[j]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif ch == ',' and depth == 1:
                has_top_comma = True
            j += 1
        if depth == 0 and has_top_comma:
            positions.append(m.start())

    if not positions:
        return src
    chars = list(src)
    for pos in reversed(positions):
        chars[pos:pos + 4] = list('atan2')
    return ''.join(chars)


def _compute_brace_depths(masked: str) -> tuple[list[int], list[bool]]:
    """Return per-character brace depth and preprocessor-line mask over comment-masked source."""
    depths = [0] * len(masked)
    is_pp = [False] * len(masked)
    brace_depth = 0
    pp_stack: list[list] = []
    in_pp_cont = False
    pos = 0

    for line in masked.splitlines(keepends=True):
        stripped = line.lstrip()
        pp_line = in_pp_cont or stripped.startswith('#')
        if pp_line:
            for k in range(pos, pos + len(line)):
                depths[k] = brace_depth
                is_pp[k] = True
            if not in_pp_cont:
                if re.match(r'#\s*if(?:n?def)?\b', stripped):
                    pp_stack.append([brace_depth, []])
                elif re.match(r'#\s*(?:elif|else)\b', stripped) and pp_stack:
                    pp_stack[-1][1].append(brace_depth)
                    brace_depth = pp_stack[-1][0]
                elif re.match(r'#\s*endif\b', stripped) and pp_stack:
                    _, branches = pp_stack.pop()
                    branches.append(brace_depth)
                    brace_depth = min(branches)
            in_pp_cont = line.rstrip('\r\n').rstrip().endswith('\\')
        else:
            for offset, ch in enumerate(line):
                depths[pos + offset] = brace_depth
                if ch == '{':
                    brace_depth += 1
                elif ch == '}':
                    brace_depth = max(0, brace_depth - 1)
        pos += len(line)

    return depths, is_pp


def _is_stmt_start(masked: str, idx: int) -> bool:
    line_start = masked.rfind('\n', 0, idx) + 1
    return masked[line_start:idx].strip() == ''


def _is_const_var_decl(masked: str, start: int) -> bool:
    """True when a top-level `const` starts a variable declaration rather than a function return type."""
    i = start
    n = len(masked)
    while i < n:
        ch = masked[i]
        if ch == '=':
            return True
        if ch in '({;':
            return False
        i += 1
    return False


def _param_edits(src: str, masked: str, p_start: int, p_end: int) -> list[tuple[int, int, str]]:
    """Collect surgical edits for one parameter span, preserving comments and whitespace."""
    seg = masked[p_start:p_end]
    tokens = [(p_start + m.start(), p_start + m.end(), m.group(0)) for m in PARAM_TOK_RE.finditer(seg)]
    if not tokens:
        return []

    has_addr_space = any(t[2] in ADDR_SPACES for t in tokens)
    edits: list[tuple[int, int, str]] = []
    is_out = False
    removed = set()

    for idx, (ts, te, text) in enumerate(tokens):
        if text in PRECISION_QUALS or text == 'in':
            del_end = te
            while del_end < p_end and src[del_end] in ' \t':
                del_end += 1
            edits.append((ts, del_end, ''))
            removed.add(idx)
        elif text in ('out', 'inout'):
            is_out = True
            del_end = te
            while del_end < p_end and src[del_end] in ' \t':
                del_end += 1
            edits.append((ts, del_end, ''))
            removed.add(idx)
        elif text == 'const' and not has_addr_space:
            del_end = te
            while del_end < p_end and src[del_end] in ' \t':
                del_end += 1
            edits.append((ts, del_end, ''))
            removed.add(idx)

    if not is_out:
        return edits

    rem = [tokens[i] for i in range(len(tokens)) if i not in removed]
    if not rem:
        return edits

    # Avoid double-referencing parameters that already have & or *
    if any(t[2] in ('&', '*') for t in rem):
        return edits

    arr_indices = [i for i, t in enumerate(rem) if t[2].startswith('[')]
    if arr_indices:
        arr_i = arr_indices[0]
        arr_s, arr_e, arr_text = rem[arr_i]
        type_start = rem[0][0]
        edits.append((type_start, type_start, 'thread '))
        if arr_i < len(rem) - 1:
            # Type-attached array: `out float[4] arr` -> `thread float (&arr)[4]`
            name_s, name_e, name_text = rem[-1]
            edits.append((arr_s, arr_e, ''))
            edits.append((name_s, name_e, f'(&{name_text}){arr_text}'))
        else:
            # Name-attached array: `inout float R[N]` -> `thread float (&R)[N]`
            name_s, name_e, name_text = rem[arr_i - 1]
            edits.append((name_s, name_e, f'(&{name_text})'))
    else:
        # Scalar/vector/struct out/inout parameter (with optional multi-word type or unnamed forward decl)
        if len(rem) == 1:
            type_start, type_end = rem[0][0], rem[0][1]
        else:
            type_start = rem[0][0]
            type_end = rem[-2][1]
        edits.append((type_start, type_start, 'thread '))
        edits.append((type_end, type_end, '&'))

    return edits


def _collect_signature_param_edits(src: str, masked: str, depths: list[int], is_pp: list[bool]) -> list[tuple[int, int, str]]:
    edits: list[tuple[int, int, str]] = []
    n = len(masked)
    i = 0

    while i < n:
        if masked[i] == '(' and depths[i] == 0 and not is_pp[i]:
            # Skip variable initializers like `const mat3 M = mat3(...)`
            line_start = masked.rfind('\n', 0, i) + 1
            before = masked[line_start:i]
            if '=' in before:
                i += 1
                continue

            # Find matching ')'
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if masked[j] == '(':
                    depth += 1
                elif masked[j] == ')':
                    depth -= 1
                j += 1
            if depth != 0:
                break

            # Only convert parameter lists belonging to function definitions or prototypes
            k = j
            while k < n and masked[k].isspace():
                k += 1
            if k < n and masked[k] in '{;':
                # Split parameter list at depth-0 commas using masked text
                p_start = i + 1
                p_depth = 0
                for c in range(i + 1, j - 1):
                    if masked[c] == '(':
                        p_depth += 1
                    elif masked[c] == ')':
                        p_depth -= 1
                    elif masked[c] == ',' and p_depth == 0:
                        edits.extend(_param_edits(src, masked, p_start, c))
                        p_start = c + 1
                edits.extend(_param_edits(src, masked, p_start, j - 1))
                i = j
                continue
        i += 1

    return edits


def _apply_edits(src: str, edits: list[tuple[int, int, str]]) -> str:
    if not edits:
        return src
    # Apply from end to start; for equal start positions preserve insertion order
    # so deletions happen cleanly with insertions at the same offset.
    indexed = [(s, e, idx, rep) for idx, (s, e, rep) in enumerate(edits)]
    indexed.sort(key=lambda x: (-x[0], -(x[1] - x[0]), -x[2]))
    out = src
    for s, e, _, rep in indexed:
        out = out[:s] + rep + out[e:]
    return out


def _convert_types_and_includes(src: str) -> str:
    parts = COMMENT_RE.split(src)
    out = []
    for idx, part in enumerate(parts):
        if not part:
            continue
        if idx % 2 == 1:
            if part.startswith('/*'):
                for pat, rep in TYPES:
                    part = re.sub(pat, rep, part)
            out.append(part)
            continue
        for line in part.splitlines(keepends=True):
            if line.lstrip().startswith('#include'):
                line = re.sub(r'\.glsl"', '.msl"', line)
            else:
                for pat, rep in TYPES:
                    line = re.sub(pat, rep, line)
            out.append(line)
    return ''.join(out)


def convert(src: str) -> str:
    src = _replace_atan2(src)
    masked = _mask_comments(src)
    depths, is_pp = _compute_brace_depths(masked)

    edits: list[tuple[int, int, str]] = []
    edits.extend(_collect_signature_param_edits(src, masked, depths, is_pp))

    for m in re.finditer(r'\b(const|constant)\b', masked):
        s, e = m.start(), m.end()
        if is_pp[s] or not _is_stmt_start(masked, s):
            continue
        kw = m.group(1)
        if kw == 'const' and depths[s] == 0 and _is_const_var_decl(masked, e):
            edits.append((s, e, 'constant'))
        elif kw == 'constant' and depths[s] > 0:
            edits.append((s, e, 'const'))

    src = _apply_edits(src, edits)
    return _convert_types_and_includes(src)


def main(argv):
    force = False
    out_path = None
    files = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ('-h', '--help'):
            print(__doc__)
            return 0
        if arg == '--force':
            force = True
        elif arg == '-o':
            if i + 1 >= len(argv):
                print(__doc__, file=sys.stderr)
                return 1
            i += 1
            out_path = argv[i]
        else:
            files.append(arg)
        i += 1

    if not files or (out_path is not None and len(files) != 1):
        print(__doc__, file=sys.stderr)
        return 1

    for f in files:
        src = Path(f)
        converted = convert(src.read_text(encoding='utf-8'))
        if out_path == '-':
            sys.stdout.write(converted)
            continue
        dst = Path(out_path) if out_path is not None else src.with_suffix('.msl')
        if dst.exists() and not force and out_path is None:
            print(f'skip {dst} (exists)')
            continue
        dst.write_text(converted, encoding='utf-8')
        print(f'wrote {dst}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

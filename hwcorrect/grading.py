"""Check each transcribed row with sympy and grade the final answer."""
import re

import sympy as sp

X = sp.Symbol('x')


def to_sympy(s):
    """'9·10/30' -> 9*10/30, '3x' -> 3*x, '2(x+1)' -> 2*(x+1)."""
    s = s.replace('·', '*').replace('−', '-')
    s = re.sub(r'(\d)x', r'\1*x', s)
    s = re.sub(r'(\d|x|\))\(', r'\1*(', s)
    s = re.sub(r'\)(\d|x)', r')*\1', s)
    return sp.sympify(s)


def _sides(text):
    return [to_sympy(p) for p in text.lstrip('⇒').split('=')]


def is_sensible(text):
    """True if the row is an equation whose number-only parts are correct and whose x has a
    solution. Used by the page reader to choose between close readings."""
    try:
        sides = _sides(text)
        if len(sides) < 2:
            return False
        for a, b in zip(sides, sides[1:]):
            d = a - b
            if d.free_symbols - {X}:
                return False
            if X in d.free_symbols:
                if not sp.solve(sp.Eq(a, b), X):
                    return False
            elif sp.simplify(d) != 0:
                return False
        return True
    except Exception:
        return False


def row_check(text):
    """(solution set for x or None, error message or '')."""
    try:
        sides = _sides(text)
    except Exception:
        return None, 'could not be read as a math expression'
    if len(sides) < 2:
        return None, 'not an equation (no "=" sign)'
    sol = None
    for a, b in zip(sides, sides[1:]):
        d = sp.simplify(a - b)
        if d.free_symbols - {X}:
            return None, f'unknown symbol {sorted(map(str, d.free_symbols - {X}))}'
        if X in d.free_symbols:
            s = set(sp.solve(sp.Eq(a, b), X))
            if sol is None:
                sol = s
            elif s != sol:
                return sol, f'the two sides give different solutions ({a} = {b})'
        elif d != 0:
            return sol, f'arithmetic error: {a} != {b}'
    return sol, ''


def final_value(text):
    """v if the row is 'x = v' or 'x = ... = v' with a plain number v at the end, else None."""
    sides = text.lstrip('⇒').split('=')
    try:
        first, last = to_sympy(sides[0]), to_sympy(sides[-1])
    except Exception:
        return None
    plain_number = re.fullmatch(r'-?\d+(?:/\d+)?', sides[-1].strip())
    return last if first == X and plain_number else None


def grade_solution(rows, problem=''):
    """rows: [{'prediction': str, 'changed': bool}]. The problem is `problem` or the first row.
    RIGHT when every row is valid, keeps the problem's solution for x, and the last row is
    'x = <correct number>'. Returns (is_right, reasons, [(row number, text, status)])."""
    texts = [r['prediction'] for r in rows]
    lines, verdict, reasons = [], True, []
    if not texts:
        return False, ['No rows were read.'], lines
    key_text = problem if problem.strip() else texts[0]
    key, err = row_check(key_text)
    if err or not key:
        return False, [f'Could not solve the problem "{key_text}": {err or "no solution"}'], lines
    for n, (t, row) in enumerate(zip(texts, rows), 1):
        sol, err = row_check(t)
        if err:
            status, ok = f'WRONG: {err}', False
        elif sol is None:
            status, ok = 'OK (numbers only)', True
        elif not sol:
            status, ok = 'WRONG: no solution for x', False
        elif sol != key:
            status, ok = (f'WRONG: this step changes x to {sorted(sol, key=str)}, '
                          f'the answer is x = {sorted(key, key=str)}'), False
        else:
            status, ok = 'OK', True
        if row.get('changed'):
            status += '  [check image: reading uncertain]'
        lines.append((n, t, status))
        if not ok and verdict:
            verdict = False
            reasons.append(f'Row {n} ({t}): {status}')
    final = final_value(texts[-1])
    if final is None:
        if verdict:
            reasons.append(f'No final answer of the form "x = number" (last row: {texts[-1]})')
        verdict = False
    elif {final} != key:
        if verdict:
            reasons.append(f'Final answer x = {final} is wrong, the answer is x = {sorted(key, key=str)}')
        verdict = False
    return verdict, reasons, lines

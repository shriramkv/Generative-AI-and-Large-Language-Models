"""Section 11.5: how good must your tests be before you trust code that you did not write?
Two small functions, twelve plausible but wrong versions of them (written by us, in the style of common mistakes), and three kinds of test.
    pip install hypothesis          # Seconds."""
import ast, copy, inspect, math
from datetime import date, timedelta as td
from hypothesis import given, settings, strategies as st, HealthCheck

# ---------- the correct versions
def due_date(received, days, holidays=()):
    """Last day to reply: `days` after receipt; if that is a weekend or holiday, the next working day."""
    due = received + td(days=days)
    while due.weekday() >= 5 or due in holidays:
        due += td(days=1)
    return due
def split_amount(paise, weights):
    """Divide an amount in paise in proportion to the weights. The parts must add up exactly."""
    total = sum(weights); parts = [paise * w // total for w in weights]
    order = sorted(range(len(weights)), key=lambda i: -(paise * weights[i] % total))
    for i in order[:paise - sum(parts)]: parts[i] += 1
    return parts

# ---------- wrong versions
def d_counts_today(r, n, h=()): return due_date(r, n - 1, h)
def d_moves_once(r, n, h=()): d = r + td(days=n); return d + td(days=1) if d.weekday() >= 5 or d in h else d
def d_moves_back(r, n, h=()):
    d = r + td(days=n)
    while d.weekday() >= 5 or d in h: d -= td(days=1)
    return d
def d_saturday_works(r, n, h=()):
    d = r + td(days=n)
    while d.weekday() == 6 or d in h: d += td(days=1)
    return d
def d_weekend_then_holiday(r, n, h=()):
    d = r + td(days=n)
    while d.weekday() >= 5: d += td(days=1)
    while d in h: d += td(days=1)                               # may land on a Saturday again
    return d
def d_working_days(r, n, h=()):
    d = r
    while n: d += td(days=1); n -= d.weekday() < 5 and d not in h
    return d
def d_ignores_holidays(r, n, h=()): return due_date(r, n)
def s_rounds_each(p, w): return [round(p * x / sum(w)) for x in w]
def s_floors_each(p, w): return [p * x // sum(w) for x in w]
def s_equal(p, w): q = [p // len(w)] * len(w); q[-1] += p - sum(q); return q
def s_last_takes_rest(p, w): q = [p * x // sum(w) for x in w]; q[-1] += p - sum(q); return q
def s_uses_rupees(p, w): q = [int(p / 100 * x / sum(w)) * 100 for x in w]; q[-1] += p - sum(q); return q
WRONG = {due_date: [d_counts_today, d_moves_once, d_moves_back, d_saturday_works, d_weekend_then_holiday, d_working_days, d_ignores_holidays],
         split_amount: [s_rounds_each, s_floors_each, s_equal, s_last_takes_rest, s_uses_rupees]}

# ---------- three kinds of test
MON = date(2026, 6, 1)
def happy(f):                                                    # the examples that a hurried reader would try
    if f in D: assert f(MON, 30) == date(2026, 7, 1); assert f(MON, 7) == date(2026, 6, 8); assert f(MON, 15) == date(2026, 6, 16)
    else: assert f(10000, [1, 1]) == [5000, 5000]; assert f(9000, [2, 1]) == [6000, 3000]; assert f(100, [1]) == [100]
def edges(f):                                                    # examples chosen from the sentences of the specification
    happy(f)
    if f in D:
        assert f(MON, 5) == date(2026, 6, 8)                     # Saturday -> Monday
        assert f(MON, 5, {date(2026, 6, 8)}) == date(2026, 6, 9)  # and Monday is a holiday
        assert f(MON, 1, {date(2026, 6, 2)}) == date(2026, 6, 3)
    else: assert f(100, [1, 1, 1]) == [34, 33, 33]; assert sum(f(101, [1, 2, 4])) == 101
opt = settings(max_examples=400, deadline=None, database=None, derandomize=True, suppress_health_check=list(HealthCheck))
def rules(f):                                                    # statements that must hold for EVERY input
    if f in D:
        @opt
        @given(st.dates(date(2026, 1, 1), date(2027, 12, 31)), st.integers(1, 60), st.sets(st.integers(0, 70), max_size=12))
        def t(r, n, off):
            h = {r + td(days=k) for k in off}; d = f(r, n, h)
            assert d >= r + td(days=n); assert d.weekday() < 5 and d not in h
            x = r + td(days=n)
            while x < d: assert x.weekday() >= 5 or x in h; x += td(days=1)      # no earlier working day was skipped
    else:
        @opt
        @given(st.integers(0, 10**7), st.lists(st.integers(1, 50), min_size=1, max_size=6))
        def t(p, w): q = f(p, w); assert sum(q) == p; assert all(abs(a * sum(w) - p * b) < sum(w) for a, b in zip(q, w))   # each within one paisa
    t()
def fails(test, f):
    try: test(f); return False
    except Exception: return True

# ---------- mutants: change one small thing in the correct code, automatically
def mutants(f):
    tree = ast.parse(inspect.getsource(f)); spots = [i for i, n in enumerate(ast.walk(tree)) if isinstance(n, (ast.Compare, ast.BinOp, ast.AugAssign, ast.BoolOp)) or (isinstance(n, ast.Constant) and isinstance(n.value, int))]
    for s in spots:
        t = copy.deepcopy(tree); n = list(ast.walk(t))[s]
        if isinstance(n, ast.Constant): n.value += 1
        elif isinstance(n, ast.Compare): n.ops[0] = {ast.GtE: ast.Gt, ast.In: ast.NotIn}.get(type(n.ops[0]), ast.Eq)()
        elif isinstance(n, ast.BoolOp): n.op = ast.And() if isinstance(n.op, ast.Or) else ast.Or()
        else: n.op = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv}[type(n.op)]()
        ns = dict(td=td, date=date); exec(compile(ast.fix_missing_locations(t), "mutant", "exec"), ns); yield ast.unparse(t).split('"""')[-1], ns[f.__name__]

D = {due_date, *WRONG[due_date]}
if __name__ == "__main__":
    import signal
    def alarm(*a): raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)                          # some mutants never finish
    def caught(test, f):
        signal.alarm(5)
        try: return fails(test, f)
        finally: signal.alarm(0)
    for good in WRONG:
        assert not any(fails(t, good) for t in (happy, edges, rules)); print(good.__name__)
        for f in WRONG[good]: print(f"   {f.__name__:24s}" + "".join(f"  {t.__name__}: {'caught' if caught(t, f) else 'MISSED'}" for t in (happy, edges, rules)))
    tot = {t.__name__: sum(caught(t, f) for g in WRONG for f in WRONG[g]) for t in (happy, edges, rules)}; print("wrong versions caught, of 12:", tot)
    score, n, alive = dict(happy=0, edges=0, rules=0), 0, []
    for good in WRONG:
        for src, m in mutants(good):
            n += 1
            if good is due_date: D.add(m)
            res = {t.__name__: caught(t, m) for t in (happy, edges, rules)}
            for k in res: score[k] += res[k]
            if not res["rules"]: alive.append(good.__name__)
    print(f"mutants killed, of {n}:", score, "  survive the rules:", alive)

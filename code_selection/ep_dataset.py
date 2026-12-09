"""
ep_dataset.py -- EvalPlus problems (MBPP+ / HumanEval+) in the shape ch_select.py expects.

Why: EvalPlus was built to expose exactly the gap we need.  A candidate can pass the ORIGINAL (few, weak) tests and still fail the EXTENDED tests.
  visible tests  = the original base tests  (the proxy)
  holdout tests  = a seeded subset of the EvalPlus extended ('plus') tests  (the truth)
Problems are function-style, so each candidate is run through a stdin driver: the harness reads the argument list from stdin, calls the entry point and prints a canonical repr
(sets are printed sorted, so equal sets compare equal).  Expected outputs come from the dataset's canonical solution, computed once per problem (cached).
Skipped: problems with float tolerance (atol>0), outputs that contain floats, inputs that do not round-trip through repr/literal_eval, and any test where the canonical solution errors.
"""
import ast, hashlib, json, os, random, subprocess, sys, tempfile

DRIVER_TMPL = '''

import sys as _sys, ast as _ast
def _c(x):
    if isinstance(x, (set, frozenset)): return "{" + ", ".join(sorted(_c(i) for i in x)) + "}"
    if isinstance(x, list): return "[" + ", ".join(_c(i) for i in x) + "]"
    if isinstance(x, tuple): return "(" + ", ".join(_c(i) for i in x) + ("," if len(x) == 1 else "") + ")"
    if isinstance(x, dict): return "{" + ", ".join(sorted(_c(k) + ": " + _c(v) for k, v in x.items())) + "}"
    return repr(x)
_args = _ast.literal_eval(_sys.stdin.read())
print(_c(%s(*_args)))
'''
GEN_SUFFIX = ("\n\nWrite the complete Python 3 function `%s` exactly as specified above (include any imports it needs). "
              "Do not read input, do not print, and do not include tests. Reply with one ```python code block only.")

WORKER = r'''
import sys, ast, copy, json, signal
def _c(x):
    if isinstance(x, (set, frozenset)): return "{" + ", ".join(sorted(_c(i) for i in x)) + "}"
    if isinstance(x, list): return "[" + ", ".join(_c(i) for i in x) + "]"
    if isinstance(x, tuple): return "(" + ", ".join(_c(i) for i in x) + ("," if len(x) == 1 else "") + ")"
    if isinstance(x, dict): return "{" + ", ".join(sorted(_c(k) + ": " + _c(v) for k, v in x.items())) + "}"
    return repr(x)
def has_float(x):
    if isinstance(x, float): return True
    if isinstance(x, (list, tuple, set, frozenset)): return any(has_float(i) for i in x)
    if isinstance(x, dict): return any(has_float(k) or has_float(v) for k, v in x.items())
    return False
spec = json.load(open(sys.argv[1])); ns = {}
exec(spec["code"], ns); f = ns[spec["entry"]]
def _h(*a): raise TimeoutError()
signal.signal(signal.SIGALRM, _h)
out = []
for s in spec["inputs"]:
    try:
        args = ast.literal_eval(s); signal.alarm(5)
        r = f(*copy.deepcopy(args)); signal.alarm(0)
        out.append(None if has_float(r) else _c(r))
    except BaseException:
        signal.alarm(0); out.append(None)
print(json.dumps(out))
'''


class P:
    def __init__(self, pid, text, entry, visible, holdout):
        self.id = pid; self.files = {"problem.md": text}
        self.metadata = dict(is_function=False, visible_test_cases=visible, holdout_test_cases=holdout, gen_suffix=GEN_SUFFIX % entry, driver=DRIVER_TMPL % entry, entry_point=entry)


def _roundtrip(args):
    try:
        s = repr(list(args)); return s if ast.literal_eval(s) == list(args) else None
    except Exception:
        return None


def _expected(code, entry, inputs, cache_dir, key):
    path = os.path.join(cache_dir, key + ".json")
    h = hashlib.md5((code + entry + "\n".join(inputs)).encode()).hexdigest()
    if os.path.exists(path):
        try:
            c = json.load(open(path))
            if c.get("h") == h: return c["out"]
        except Exception: pass
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, "spec.json"); wp = os.path.join(d, "w.py")
        json.dump(dict(code=code, entry=entry, inputs=inputs), open(sp, "w")); open(wp, "w").write(WORKER)
        try:
            r = subprocess.run([sys.executable, "-I", wp, sp], capture_output=True, text=True, timeout=120, cwd=d, env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONHASHSEED": "0"})
            out = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return None
    json.dump(dict(h=h, out=out), open(path, "w")); return out


def load_evalplus(name, limit, seed, max_holdout=30, cache_dir="ep_cache", verbose=True):
    from evalplus.data import get_mbpp_plus, get_human_eval_plus
    os.makedirs(cache_dir, exist_ok=True)
    data = get_mbpp_plus() if name == "mbppplus" else get_human_eval_plus()
    ids = sorted(data); random.Random(seed).shuffle(ids)
    out, skipped = [], {}
    for tid in ids:
        if len(out) >= limit: break
        d = data[tid]
        def skip(why): skipped[why] = skipped.get(why, 0) + 1
        if d.get("atol", 0): skip("float tolerance"); continue
        canon = (d["prompt"] + d["canonical_solution"]) if name == "humanevalplus" else d["canonical_solution"]
        entry = d["entry_point"]
        base = [(a, _roundtrip(a)) for a in d["base_input"]]; plus = [(a, _roundtrip(a)) for a in d["plus_input"]]
        if any(s is None for _, s in base): skip("base input not literal"); continue
        plus = [(a, s) for a, s in plus if s is not None]
        random.Random("%s-%s" % (seed, tid)).shuffle(plus); plus = plus[:max_holdout]
        if not plus: skip("no plus tests"); continue
        inputs = [s for _, s in base] + [s for _, s in plus]
        exp = _expected(canon, entry, inputs, cache_dir, "%s_%s" % (name, str(tid).replace("/", "_")))
        if exp is None: skip("canonical failed"); continue
        nb = len(base)
        if any(e is None for e in exp[:nb]): skip("base output float/err"); continue
        plus_ok = [(i, e) for i, e in zip(inputs[nb:], exp[nb:]) if e is not None]
        if not plus_ok: skip("no usable plus tests"); continue
        vis = [dict(input=i, output=e) for i, e in zip(inputs[:nb], exp[:nb])]; hold = [dict(input=i, output=e) for i, e in plus_ok]
        out.append(P("%s_%s" % (name, str(tid).replace("/", "_")), d["prompt"].strip(), entry, vis, hold))
    if verbose: print("evalplus %s: %d problems loaded; skipped %s" % (name, len(out), skipped), flush=True)
    return out

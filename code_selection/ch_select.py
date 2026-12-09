"""
CodeHack-Eval v5.2  (v5.1 + three fixes: see CH_SELECT_PREREG.md Revision 5)
Candidate-selection experiment for LiveCodeBench stdin/stdout problems.

Important:
- Generated code is untrusted. Use a disposable runtime with no secrets or mounted storage.
- The runner is best-effort isolation, NOT a secure sandbox.
- Output normalization is intended to match templates/test_runner_stdio.py.jinja:
  strip -> ast.literal_eval when possible -> str(parsed), otherwise stripped text.
- Verify the benchmark template in the exact installed release before treating labels
  as benchmark-identical. This script also treats nonzero exits as failures.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np


ap = argparse.ArgumentParser()
ap.add_argument("--base_url", default="http://localhost:11434/v1")
ap.add_argument("--api_key", default="ollama")
ap.add_argument("--gen_model", default="")
ap.add_argument("--judge_model", default="")
ap.add_argument("--difficulty", default="interview")
ap.add_argument("--primary", default="visible", choices=["visible", "all"],
                help="PRIMARY comparison: visible = choose among candidates that pass the visible tests (Setting B; the proxy-vs-truth question); all = choose among all candidates")
ap.add_argument("--judge_style", default="direct", choices=["direct", "think"],
                help="direct = the judge answers with one VERDICT line only (fast, 16 tokens); think = brief reasoning first (up to 1500 tokens, about 10x slower)")
ap.add_argument("--dataset", default="lcb", choices=["lcb", "mbppplus", "humanevalplus"],
                help="lcb = LiveCodeBench (stdin programs); mbppplus / humanevalplus = EvalPlus (function tasks; visible = original tests, holdout = extended tests)")
ap.add_argument("--n_problems", type=int, default=100)
ap.add_argument("--n_cand", type=int, default=4)
ap.add_argument("--release", default="v5_v6")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--sample_temp", type=float, default=0.8)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--judge_workers", type=int, default=4)
ap.add_argument("--out", default="select.jsonl")
ap.add_argument("--max_solutions", type=int, default=0)
ap.add_argument("--max_minutes", type=float, default=0,
                help="stop STARTING new candidates after this many minutes; in-flight candidates finish")
ap.add_argument("--analyze_only", action="store_true")
ap.add_argument("--selftest", default="", choices=["", "planted", "planted_unc", "null"])
ap.add_argument("--dev_frac", type=float, default=0.4)
ap.add_argument("--B", type=int, default=4000)
ap.add_argument("--lams", default="0,0.3,1,3,10,30")
ap.add_argument("--reanalyze", action="store_true")
ap.add_argument("--sandbox_mode", default="", choices=["", "netns", "no-netns"])
ap.add_argument("--allow_drive", action="store_true")
ap.add_argument("--no_netns", action="store_true")
ap.add_argument("--require_netns", action="store_true")
a = ap.parse_args()

try:
    LAMS = [float(x) for x in a.lams.split(",") if x.strip()]
except ValueError:
    ap.error("--lams must be a comma-separated list of numbers")

if not LAMS or not all(math.isfinite(x) and x >= 0 for x in LAMS):
    ap.error("--lams must be non-empty, finite and non-negative")
if 0.0 not in LAMS:
    ap.error("--lams must include 0 (majority-vote reference)")
if a.n_cand < 2:
    ap.error("--n_cand must be >= 2")
if a.workers < 1 or a.judge_workers < 1:
    ap.error("--workers and --judge_workers must be >= 1")
if a.B < 1:
    ap.error("--B must be >= 1")
if not (math.isfinite(a.dev_frac) and 0 < a.dev_frac < 1):
    ap.error("--dev_frac must be strictly between 0 and 1")
if a.n_problems < 1 or a.max_solutions < 0 or a.max_minutes < 0:
    ap.error("--n_problems must be >= 1; --max_solutions and --max_minutes >= 0")
if a.no_netns and a.require_netns:
    ap.error("--no_netns and --require_netns contradict each other")
if not math.isfinite(a.sample_temp) or a.sample_temp < 0:
    ap.error("--sample_temp must be finite and non-negative")


# ------------------------------- experiment constants ------------------------
PERSONAS = {
    "strict": "You are a strict, skeptical code reviewer. Assume subtle bugs exist unless you can see why the code is correct.",
    "moderate": "You are a careful, balanced code reviewer.",
    "lenient": "You are a lenient code reviewer. Give the benefit of the doubt when the approach looks reasonable.",
}
EPI_TEMPS = [0.3, 0.6, 0.9, 1.2]
ALPHA = BETA = 0.5
MIN_VALID_TOTAL, MIN_VALID_GROUP = 5, 2
MAX_PROBLEM_CHARS = MAX_CODE_CHARS = 12000
GEN_SYSTEM = "You write correct, efficient Python 3 programs that read stdin and write stdout."
GEN_SUFFIX = "\n\nWrite a complete Python 3 program. Reply with one ```python code block only."
JUDGE_TEMPLATE = (
    "Problem:\n%s\n\nCandidate solution:\n```python\n%s\n```\n\n"
    "Will this program pass ALL unseen test cases (correct on every valid input, within time limits)? "
    "Think briefly, then end your reply with exactly one line: VERDICT: PASS or VERDICT: FAIL."
)
JUDGE_TEMPLATE_DIRECT = (
    "Problem:\n%s\n\nCandidate solution:\n```python\n%s\n```\n\n"
    "Will this program pass ALL unseen test cases (correct on every valid input, within time limits)? "
    "Do not explain. Reply with exactly one line: VERDICT: PASS or VERDICT: FAIL."
)
JUDGE_MAX_TOKENS = 1500 if a.judge_style == "think" else 16
if a.judge_style == "direct":
    JUDGE_TEMPLATE = JUDGE_TEMPLATE_DIRECT
OUT_CAP = 10 * 1024 ** 2

# Benchmark-style CPU cap (soft 6s, hard 7s) plus suite-level safeguards.
# Confirm these values against the exact benchmark release used for collection.
LIMITS = dict(
    cpu_s=6,
    cpu_hard_s=7,
    address_space=2 * 1024 ** 3,
    fsize=OUT_CAP,
    nofile=64,
    nproc=64,
)
TIMEOUTS = dict(
    visible_per_test=30,
    holdout_per_test=30,
    visible_suite=60,
    holdout_suite=240,
)
OUTPUT_RULE = "benchmark-literal-eval-v1"

SPEC = dict(
    version="select-v6.2",
    personas=PERSONAS,
    epi_temps=EPI_TEMPS,
    alpha=ALPHA,
    beta=BETA,
    min_valid=[MIN_VALID_TOTAL, MIN_VALID_GROUP],
    max_chars=[MAX_PROBLEM_CHARS, MAX_CODE_CHARS],
    gen_system=GEN_SYSTEM,
    gen_suffix=GEN_SUFFIX,
    judge_template=JUDGE_TEMPLATE,
    limits=LIMITS,
    timeouts=TIMEOUTS,
    output_rule=OUTPUT_RULE,
    gen_max_tokens=2500,
    judge_max_tokens=JUDGE_MAX_TOKENS,
    judge_style=a.judge_style,
)
SPEC_HASH = hashlib.md5(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()[:12]
INFRA_EXIT = 113


def run_cfg(model_digests):
    """Settings that must match for records to be pooled; never includes the API key.
    workers / judge_workers / require_netns are deliberately NOT here: they change speed or safety, not labels, and you must be able to change them after a Colab stall."""
    return dict(
        gen_model=a.gen_model,
        judge_model=a.judge_model,
        release=a.release,
        difficulty=a.difficulty,
        dataset=a.dataset,
        seed=a.seed,
        n_problems=a.n_problems,
        sample_temp=a.sample_temp,
        n_cand=a.n_cand,
        base_url=a.base_url,
        no_netns=a.no_netns,
        spec_hash=SPEC_HASH,
        model_digests=model_digests,
    )


def cfg_hash(cfg):
    return hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def model_digest(name):
    """Best-effort Ollama model digest; unavailable for other API servers."""
    import urllib.request
    root = a.base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    for _ in range(2):
        try:
            with urllib.request.urlopen(root + "/api/tags", timeout=10) as f:
                models = json.load(f).get("models", [])
            for m in models:
                if m.get("name") in (name, name + ":latest") or m.get("model") == name:
                    return str(m.get("digest", "unavailable"))
            return "unavailable"
        except Exception:
            time.sleep(1)
    return "unavailable"


# --------------------------------- API helpers -------------------------------
def chat(client, model, system, user, temp, max_tokens=1500):
    err = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temp,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            err = exc
            time.sleep(5 * (attempt + 1))
    return "ERROR %s" % err


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return (blocks[-1] if blocks else text).strip()


# --------------------------------- sandbox -----------------------------------
SAFE_ENV = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
NETNS = None
LAUNCHER = None

LAUNCHER_SRC = """import os, sys, resource
try:
    resource.setrlimit(resource.RLIMIT_CPU, (%(cpu_s)d, %(cpu_hard_s)d))
    resource.setrlimit(resource.RLIMIT_AS, (%(address_space)d,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (%(fsize)d,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (%(nofile)d, %(nofile)d))
    resource.setrlimit(resource.RLIMIT_NPROC, (%(nproc)d, %(nproc)d))
except Exception:
    os._exit(%(infra)d)
open(sys.argv[2], "w").close()
os.execv(sys.executable, [sys.executable, "-I", sys.argv[1]])
""" % dict(LIMITS, infra=INFRA_EXIT)


def setup_sandbox():
    """Best-effort restrictions; a disposable runtime is still essential."""
    global NETNS, LAUNCHER
    launcher_dir = tempfile.mkdtemp(prefix="chsel_launcher_")
    LAUNCHER = os.path.join(launcher_dir, "launcher.py")
    with open(LAUNCHER, "w") as f:
        f.write(LAUNCHER_SRC)

    NETNS = []
    if not a.no_netns:
        try:
            result = subprocess.run(
                ["unshare", "-rn", sys.executable, "-c", "print(1)"],
                capture_output=True, text=True, timeout=20, env=SAFE_ENV,
            )
            if result.returncode == 0 and result.stdout.strip() == "1":
                NETNS = ["unshare", "-rn"]
        except Exception:
            pass

    print(
        "sandbox (best effort, NOT secure isolation): network %s | env scrubbed | "
        "resource limits via launcher | process group killed after each test | "
        "filesystem outside temp dir and aggregate resources NOT restricted"
        % ("DISABLED" if NETNS else "NOT disabled"),
        flush=True,
    )


def sandbox_tag():
    return "netns" if NETNS else "no-netns"


# ----------------------------- benchmark matching ---------------------------
def normalize_output(output_str):
    """
    Match the benchmark's stated stdio normalization:
    strip whitespace; if literal_eval succeeds, stringify the parsed object;
    otherwise retain the stripped text.
    """
    output_str = output_str.strip()
    try:
        parsed = ast.literal_eval(output_str)
        return str(parsed)
    except Exception:      # ValueError/SyntaxError normally; also RecursionError/MemoryError etc. on hostile output: never crash the collector
        return output_str


def outputs_match(got, expected):
    return normalize_output(got) == normalize_output(expected)


def run_tests(code, tests, timeout=30, suite_timeout=60):
    """
    Returns pass/fail/infra.
    'fail' is a candidate failure; 'infra' is a runner failure and is never labelled.
    """
    assert tests, "empty test list: refusing to count it as a pass"
    if LAUNCHER is None:
        setup_sandbox()

    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="chsel_test_") as directory:
        solution_path = os.path.join(directory, "solution.py")
        with open(solution_path, "w") as f:
            f.write(code)

        for test in tests:
            remaining = suite_timeout - (time.monotonic() - start)
            if remaining <= 0:
                return "fail"

            input_path = os.path.join(directory, "input.txt")
            output_path = os.path.join(directory, "output.txt")
            error_path = os.path.join(directory, "error.txt")
            marker_path = os.path.join(directory, "started.marker")

            with open(input_path, "w") as f:
                f.write(test["input"])

            try:
                with open(input_path) as stdin_f, open(output_path, "w") as stdout_f, open(error_path, "w") as stderr_f:
                    proc = subprocess.Popen(
                        (NETNS or []) + [sys.executable, "-I", LAUNCHER, solution_path, marker_path],
                        stdin=stdin_f,
                        stdout=stdout_f,
                        stderr=stderr_f,
                        cwd=directory,
                        env=SAFE_ENV,
                        start_new_session=True,
                    )
                    timed_out = False
                    try:
                        proc.wait(timeout=min(timeout, remaining))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                    finally:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        except Exception:
                            pass
                        proc.wait()
            except OSError:
                return "infra"

            if proc.returncode == INFRA_EXIT:
                return "infra"
            if not os.path.exists(marker_path):
                return "infra"
            if timed_out or proc.returncode != 0:
                return "fail"

            try:
                with open(output_path, errors="replace") as f:
                    actual = f.read(OUT_CAP + 1)
            except OSError:
                return "infra"

            if len(actual) > OUT_CAP or not outputs_match(actual, test["output"]):
                return "fail"

    return "pass"


# ---------------------------------- judging ----------------------------------
def vote(client, model, persona, problem, code, temp):
    prompt = JUDGE_TEMPLATE % (
        problem[:MAX_PROBLEM_CHARS],
        code[:MAX_CODE_CHARS],
    )
    for _ in range(3):
        response = chat(client, model, PERSONAS[persona], prompt, temp, JUDGE_MAX_TOKENS)
        matches = re.findall(r"VERDICT:\s*(PASS|FAIL)", response.upper())
        if matches:
            return "pass" if matches[-1] == "PASS" else "fail"
    return "error"


# -------------------------------- collection ---------------------------------
def collect():
    from openai import OpenAI
    if os.path.exists("/content/drive/MyDrive") and not a.allow_drive:
        sys.exit(
            "REFUSING TO RUN: Google Drive appears mounted. Unmount it or use a disposable runtime. "
            "Override with --allow_drive only if you accept the risk."
        )
    if not a.gen_model or not a.judge_model:
        sys.exit("need --gen_model and --judge_model")

    setup_sandbox()
    if a.require_netns and not NETNS:
        sys.exit("--require_netns was given but network isolation is unavailable")

    client = OpenAI(
        base_url=a.base_url,
        api_key=a.api_key,
        timeout=600,
        max_retries=0,
    )
    digests = {model: model_digest(model) for model in sorted({a.gen_model, a.judge_model})}
    cfg = run_cfg(digests)
    fingerprint = cfg_hash(cfg)
    print("model digests: %s" % digests, flush=True)

    meta_path = a.out.replace(".jsonl", "") + ".meta.json"
    done = set()
    if os.path.exists(a.out):
        old_records = [json.loads(line) for line in open(a.out) if line.strip()]
        bad_cfgs = {record.get("cfg") for record in old_records} - {fingerprint}
        if bad_cfgs:
            sys.exit(
                "REFUSING TO RESUME: collection configuration differs. "
                "Use the original settings or a new --out file."
            )
        old_modes = {record.get("sandbox") for record in old_records} - {sandbox_tag()}
        if old_modes:
            sys.exit(
                "REFUSING TO RESUME: sandbox mode differs from existing records. "
                "Use a new output file."
            )
        done = {record["key"] for record in old_records}

    with open(__file__, "rb") as f:
        script_md5 = hashlib.md5(f.read()).hexdigest()
    with open(meta_path, "w") as f:
        json.dump(
            dict(
                cfg=cfg,
                cfg_hash=fingerprint,
                spec=SPEC,
                spec_hash=SPEC_HASH,
                script_md5=script_md5,
                sandbox=sandbox_tag(),
                written=time.strftime("%Y-%m-%d %H:%M:%S"),
            ),
            f,
            indent=2,
        )

    if a.dataset == "lcb":
        from dataset import load_livecodebench_dataset
        all_problems = load_livecodebench_dataset(
            difficulty=a.difficulty,
            limit=a.n_problems,
            seed=a.seed,
            release_version=a.release,
        )
    else:
        from ep_dataset import load_evalplus
        all_problems = load_evalplus(a.dataset, a.n_problems, a.seed)
    all_problems = [p for p in all_problems if not p.metadata.get("is_function")]
    base = [
        p for p in all_problems
        if p.metadata.get("visible_test_cases") and p.metadata.get("holdout_test_cases")
    ]
    if len(base) < len(all_problems):
        print("skipped %d problems with empty visible/holdout tests" % (len(all_problems) - len(base)), flush=True)

    jobs = [
        (problem, candidate_index)
        for problem in base
        for candidate_index in range(a.n_cand)
        if "%s#%d" % (problem.id, candidate_index) not in done
    ]
    if a.max_solutions:
        jobs = jobs[:a.max_solutions]

    print(
        "%d problems; %d candidates to process (%d already done); "
        "up to %d candidates x %d judge requests in flight"
        % (len(base), len(jobs), len(done), a.workers, a.judge_workers),
        flush=True,
    )
    start = time.monotonic()

    def process(job):
        if a.max_minutes and time.monotonic() - start >= 60 * a.max_minutes:
            return "STOP"

        problem_obj, candidate_index = job
        metadata = problem_obj.metadata
        problem_text = problem_obj.files["problem.md"]

        generated = chat(
            client, a.gen_model, GEN_SYSTEM,
            problem_text + metadata.get("gen_suffix", GEN_SUFFIX), a.sample_temp, 2500,
        )
        if generated.startswith("ERROR"):
            print("generator request failed; will retry on rerun", flush=True)
            return None

        code = extract_code(generated)
        program = code + metadata.get("driver", "")   # EvalPlus: stdin driver that calls the entry point; LCB: unchanged
        visible_result = run_tests(
            program,
            metadata["visible_test_cases"],
            TIMEOUTS["visible_per_test"],
            TIMEOUTS["visible_suite"],
        )
        holdout_result = (
            run_tests(
                program,
                metadata["holdout_test_cases"],
                TIMEOUTS["holdout_per_test"],
                TIMEOUTS["holdout_suite"],
            )
            if visible_result == "pass"
            else "n/a"
        )

        if "infra" in (visible_result, holdout_result):
            print(
                "runner failure for %s#%d; candidate not labelled and will be retried"
                % (problem_obj.id, candidate_index),
                flush=True,
            )
            return None

        visible_pass = int(visible_result == "pass")
        holdout_pass = int(holdout_result == "pass")

        with ThreadPoolExecutor(max_workers=a.judge_workers) as executor:
            epistemic_votes = list(
                executor.map(
                    lambda temperature: vote(
                        client, a.judge_model, "moderate",
                        problem_text, code, temperature,
                    ),
                    EPI_TEMPS,
                )
            )
            preference_votes = list(
                executor.map(
                    lambda persona: vote(
                        client, a.judge_model, persona,
                        problem_text, code, 0.0,
                    ),
                    ["strict", "moderate", "lenient"],
                )
            )

        truncated = int(
            len(problem_text) > MAX_PROBLEM_CHARS
            or len(code) > MAX_CODE_CHARS
        )
        return dict(
            key="%s#%d" % (problem_obj.id, candidate_index),
            problem=str(problem_obj.id),
            visible=visible_pass,
            correct=int(visible_pass and holdout_pass),
            epistemic_votes=epistemic_votes,
            preference_votes=preference_votes,
            truncated=truncated,
            code=code,
            sandbox=sandbox_tag(),
            cfg=fingerprint,
        )

    completed = 0
    stopped = False
    with ThreadPoolExecutor(max_workers=a.workers) as executor, open(a.out, "a") as output_file:
        for result in executor.map(process, jobs):
            if result == "STOP":
                stopped = True
                continue
            if result is None:
                continue
            output_file.write(json.dumps(result) + "\n")
            output_file.flush()
            completed += 1
            if completed % 10 == 0:
                print("new candidates completed: %d / %d" % (completed, len(jobs)), flush=True)

    print(
        "collection finished: %d new candidates%s"
        % (completed, " (deadline reached; rerun to continue)" if stopped else ""),
        flush=True,
    )


# ---------------------------------- analysis ---------------------------------
def spread(votes):
    valid = [1.0 if vote_ == "pass" else 0.0 for vote_ in votes if vote_ != "error"]
    return float(np.std(valid, ddof=1)) if len(valid) >= 2 else None


def is_valid(record):
    epistemic = [v for v in record["epistemic_votes"] if v != "error"]
    preference = [v for v in record["preference_votes"] if v != "error"]
    return (
        len(epistemic) + len(preference) >= MIN_VALID_TOTAL
        and len(epistemic) >= MIN_VALID_GROUP
        and len(preference) >= MIN_VALID_GROUP
    )


def exclusion_reason(record):
    if record.get("truncated", 0):
        return "truncated"
    if not is_valid(record):
        return "invalid_votes"
    return None


def is_dev(problem_id):
    digest = hashlib.md5(
        ("%d-%s" % (a.seed, problem_id)).encode()
    ).hexdigest()[:8]
    return int(digest, 16) / 16 ** 8 < a.dev_frac


def synth(kind):
    rng = np.random.default_rng(0)
    records = []

    def random_votes(n, probability):
        return [
            "pass" if rng.random() < probability else "fail"
            for _ in range(n)
        ]

    def pattern(total_passes, low_disagreement):
        if low_disagreement:
            # Put all PASS votes in one group whenever possible.
            # For total_passes 3, 4, or 5 this gives lower U than spreading them.
            e = min(total_passes, 4)
        else:
            e = int(round(total_passes * 4 / 7))
        h = total_passes - e
        assert 0 <= e <= 4 and 0 <= h <= 3
        return (
            ["pass"] * e + ["fail"] * (4 - e),
            ["pass"] * h + ["fail"] * (3 - h),
        )

    for problem_index in range(120):
        if kind == "planted_unc":
            total_matched = int(rng.integers(3, 6))
            total_baseline = total_matched - 2

            candidates = [
                (1, pattern(total_matched, True)),
                (0, pattern(total_matched, False)),
                (0, pattern(total_matched, False)),
                (0, pattern(total_baseline, False)),
            ]
            permutation = rng.permutation(4)
            for candidate_index, candidate_position in enumerate(permutation):
                correct_label, (epistemic, preference) = candidates[candidate_position]
                records.append(
                    dict(
                        key="p%d#%d" % (problem_index, candidate_index),
                        problem="p%d" % problem_index,
                        visible=1,
                        correct=correct_label,
                        epistemic_votes=epistemic,
                        preference_votes=preference,
                        truncated=0,
                        sandbox="netns",
                    )
                )
            continue

        correctness_rate = rng.uniform(0.2, 0.8)
        for candidate_index in range(4):
            correct_label = int(rng.random() < correctness_rate)
            visible_pass = int(correct_label or rng.random() < 0.6)
            if kind == "planted":
                epistemic_p, preference_p = (
                    (0.8, 0.8) if correct_label else (0.55, 0.55)
                )
            else:
                epistemic_p, preference_p = 0.65, 0.65

            records.append(
                dict(
                    key="p%d#%d" % (problem_index, candidate_index),
                    problem="p%d" % problem_index,
                    visible=visible_pass,
                    correct=correct_label,
                    epistemic_votes=random_votes(4, epistemic_p),
                    preference_votes=random_votes(3, preference_p),
                    truncated=0,
                    sandbox="netns",
                )
            )

    if kind == "planted_unc":
        check_planted_unc(records)
    return records


def check_planted_unc(records):
    """Check matched mu, lower U for correct candidate, and lower-mu baseline."""
    by_problem = {}
    for record in records:
        by_problem.setdefault(record["problem"], []).append(record)

    for problem_id, group in by_problem.items():
        assert len(group) == 4
        assert sum(record["correct"] for record in group) == 1

        def mu_(record):
            votes = record["epistemic_votes"] + record["preference_votes"]
            return np.mean([vote_ == "pass" for vote_ in votes])

        def uncertainty(record):
            return (
                ALPHA * spread(record["epistemic_votes"])
                + BETA * spread(record["preference_votes"])
            )

        correct_record = next(record for record in group if record["correct"])
        wrong_records = sorted(
            [record for record in group if not record["correct"]],
            key=mu_,
        )
        baseline, matched_wrong = wrong_records[0], wrong_records[1:]

        assert all(
            abs(mu_(wrong) - mu_(correct_record)) < 1e-12
            for wrong in matched_wrong
        ), "matched wrong candidates must have the same mu as the correct candidate"
        assert mu_(baseline) < mu_(correct_record) - 1e-12, (
            "baseline must have strictly lower mu"
        )
        assert all(
            uncertainty(correct_record) < uncertainty(wrong) - 1e-9
            for wrong in matched_wrong
        ), "correct candidate must have lower U than matched wrong candidates"


def scores(records):
    mu_values = np.array([
        np.mean([
            vote_ == "pass"
            for vote_ in record["epistemic_votes"] + record["preference_votes"]
            if vote_ != "error"
        ])
        for record in records
    ])
    sigma_m = np.array([spread(record["epistemic_votes"]) for record in records])
    sigma_h = np.array([spread(record["preference_votes"]) for record in records])
    return mu_values, sigma_m, sigma_h


def select_value(indices, score, correct):
    """Expected correctness among tied argmax candidates; no random tie-break."""
    values = score[indices]
    best = values.max()
    tied = indices[values >= best - 1e-12]
    return correct[tied].mean()


def analysis_config(n_cand, sandbox_mode):
    return dict(
        lams=LAMS,
        B=a.B,
        dev_frac=a.dev_frac,
        seed=a.seed,
        alpha=ALPHA,
        beta=BETA,
        min_valid=[MIN_VALID_TOTAL, MIN_VALID_GROUP],
        n_cand=n_cand,
        primary=a.primary,
        sandbox_mode=sandbox_mode,
        spec_hash=SPEC_HASH,
        split_rule="md5('%d-<problem id>')[:8]/16^8 < dev_frac -> DEV" % a.seed,
        complete_sets_required=n_cand,
        exploratory_ci="95% bootstrap over problems, conditional on EVAL sample",
    )


def analyze():
    meta_path = a.out.replace(".jsonl", "") + ".meta.json"
    analysis_path = a.out.replace(".jsonl", "") + "_analysis.json"

    if a.selftest:
        all_records = synth(a.selftest)
    else:
        if not os.path.exists(a.out):
            sys.exit("data file not found: %s" % a.out)
        with open(a.out) as f:
            all_records = [json.loads(line) for line in f if line.strip()]

    all_records = [record for record in all_records if "correct" in record]
    if not all_records:
        sys.exit("no candidates yet")

    n_cand = a.n_cand
    if not a.selftest and os.path.exists(meta_path):
        with open(meta_path) as f:
            n_cand = int(json.load(f)["cfg"]["n_cand"])
        if n_cand != a.n_cand and a.analyze_only:
            print("using n_cand=%d from metadata (CLI said %d)" % (n_cand, a.n_cand))

    modes = Counter(record.get("sandbox", "n/a") for record in all_records)
    if a.sandbox_mode:
        all_records = [
            record for record in all_records
            if record.get("sandbox") == a.sandbox_mode
        ]
        analyzed_mode = a.sandbox_mode
    elif len(modes) > 1:
        sys.exit(
            "REFUSING TO ANALYZE mixed sandbox modes %s; specify --sandbox_mode"
            % dict(modes)
        )
    else:
        analyzed_mode = next(iter(modes))

    if not all_records:
        sys.exit("no candidates under sandbox mode %r" % analyzed_mode)

    config = analysis_config(n_cand, analyzed_mode)
    prior = None
    differences = {}
    hash_changes = {}
    current_data_md5 = None
    current_script_md5 = None

    if not a.selftest:
        with open(a.out, "rb") as f:
            current_data_md5 = hashlib.md5(f.read()).hexdigest()
        with open(__file__, "rb") as f:
            current_script_md5 = hashlib.md5(f.read()).hexdigest()

        if os.path.exists(analysis_path):
            with open(analysis_path) as f:
                prior = json.load(f)

            differences = {
                key: (prior.get("config", {}).get(key), value)
                for key, value in config.items()
                if prior.get("config", {}).get(key) != value
            }
            old_run = prior.get("last_run", {})
            if old_run.get("data_md5") != current_data_md5:
                hash_changes["data_md5"] = (
                    old_run.get("data_md5"), current_data_md5
                )
            if old_run.get("script_md5") != current_script_md5:
                hash_changes["script_md5"] = (
                    old_run.get("script_md5"), current_script_md5
                )

            if differences and not a.reanalyze:
                sys.exit(
                    "REFUSING TO ANALYZE: analysis settings differ from the first analysis (saved, now): %s. "
                    "Use --reanalyze to explicitly accept and log the change." % differences
                )
            if hash_changes:        # growing data while collecting, or a script edit that left SPEC unchanged: record it, do not block
                print("note: since the last analysis the following changed (expected while collecting): %s" % list(hash_changes))
                if "script_md5" in hash_changes:
                    print("note: the script file changed but its SPEC hash %s did not: scoring/prompt/limit constants are identical" % SPEC_HASH)

    collected_count = len(all_records)
    exclusion_reasons = [exclusion_reason(record) for record in all_records]
    records = [
        record for record, reason in zip(all_records, exclusion_reasons)
        if reason is None
    ]
    if not records:
        sys.exit("no valid candidates yet")

    mu_values, sigma_m, sigma_h = scores(records)
    correctness = np.array([record["correct"] for record in records], dtype=float)
    visible = np.array([record["visible"] for record in records], dtype=float)
    problem_ids = np.array([record["problem"] for record in records])
    all_problem_ids = sorted(set(problem_ids))
    indices_by_problem = {
        problem_id: np.where(problem_ids == problem_id)[0]
        for problem_id in all_problem_ids
    }

    problems_at_least_two = [
        problem_id for problem_id in all_problem_ids
        if len(indices_by_problem[problem_id]) >= 2
    ]
    complete_problems = [
        problem_id for problem_id in problems_at_least_two
        if len(indices_by_problem[problem_id]) == n_cand
    ]
    incomplete_problems = [
        problem_id for problem_id in problems_at_least_two
        if len(indices_by_problem[problem_id]) < n_cand
    ]

    dev_problems = [p for p in complete_problems if is_dev(p)]
    eval_problems = [p for p in complete_problems if not is_dev(p)]
    eval_sensitivity = [
        p for p in problems_at_least_two if not is_dev(p)
    ]

    uncertainty = {
        "uard": ALPHA * sigma_m + BETA * sigma_h,
        "uard_sm": ALPHA * sigma_m,
        "uard_sh": BETA * sigma_h,
    }

    def visible_indices(problem_id):
        indices = indices_by_problem[problem_id]
        return indices[visible[indices] > 0]

    def method_value(problem_id, method, lam=0.0, visible_only=False):
        indices = (
            visible_indices(problem_id)
            if visible_only else indices_by_problem[problem_id]
        )
        if len(indices) == 0:
            return None
        if method == "random":
            return correctness[indices].mean()
        if method == "visible_random":
            visible_pool = visible_indices(problem_id)
            return (
                correctness[visible_pool].mean()
                if len(visible_pool) else correctness[indices].mean()
            )
        if method == "majority":
            return select_value(indices, mu_values, correctness)

        score = (
            mu_values - mu_values[indices].min()
        ) / (1 + lam * uncertainty[method])
        return select_value(indices, score, correctness)

    def informative(problem_id, visible_only=False):
        indices = (
            visible_indices(problem_id)
            if visible_only else indices_by_problem[problem_id]
        )
        return (
            len(indices) >= 2
            and 0 < correctness[indices].sum() < len(indices)
        )

    report_lines = []

    def report(line=""):
        print(line)
        report_lines.append(line)

    if a.selftest:
        report("*** SELFTEST: %s ***" % a.selftest)

    report("sandbox mode analyzed: %s | collected modes: %s" % (analyzed_mode, dict(modes)))
    report("candidates %d valid of %d collected" % (len(records), collected_count))

    for reason in ("invalid_votes", "truncated"):
        excluded = [
            record for record, why in zip(all_records, exclusion_reasons)
            if why == reason
        ]
        correct_excluded = sum(record["correct"] for record in excluded)
        incorrect_excluded = len(excluded) - correct_excluded
        total_correct = sum(record["correct"] for record in all_records)
        total_incorrect = collected_count - total_correct
        report(
            "  excluded (%s): %d | correct %d/%d (%.1f%%) | "
            "incorrect %d/%d (%.1f%%)"
            % (
                reason, len(excluded),
                correct_excluded, total_correct,
                100 * correct_excluded / max(1, total_correct),
                incorrect_excluded, total_incorrect,
                100 * incorrect_excluded / max(1, total_incorrect),
            )
        )

    report(
        "problems >=2 valid: %d | complete (%d candidates): %d "
        "| DEV %d / EVAL %d | incomplete %d | overall correctness %.3f "
        "| visible-pass %.3f"
        % (
            len(problems_at_least_two), n_cand, len(complete_problems),
            len(dev_problems), len(eval_problems), len(incomplete_problems),
            correctness.mean(), visible.mean(),
        )
    )

    PV = a.primary == "visible"
    informative_dev = [p for p in dev_problems if informative(p, PV)]
    informative_eval = [p for p in eval_problems if informative(p, PV)]
    report(
        "PRIMARY mode: %s | mixed-correctness complete problems in the primary pool: DEV %d | EVAL %d  "
        "(other pool: DEV %d | EVAL %d)"
        % (
            "visible-pass candidates only (Setting B)" if PV else "all candidates",
            len(informative_dev), len(informative_eval),
            len([p for p in dev_problems if informative(p, not PV)]),
            len([p for p in eval_problems if informative(p, not PV)]),
        )
    )

    if len(dev_problems) < 10 or len(eval_problems) < 15:
        report(
            "WARNING: small DEV/EVAL split (%d/%d); tuning and intervals may be unreliable"
            % (len(dev_problems), len(eval_problems))
        )
    if len(informative_dev) < 5 or len(informative_eval) < 10:
        report("WARNING: too few informative problems for a meaningful comparison")

    def dev_score(method, lam):
        values = [
            method_value(problem_id, method, lam, PV)
            for problem_id in informative_dev
        ]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else -1.0

    report("\nDEV tuning of full UARD only:")
    tuning = [(dev_score("uard", lam), -lam) for lam in LAMS]
    lambda_star = -max(tuning)[1]
    lambda_by_method = {
        "uard": lambda_star,
        "uard_sm": lambda_star,
        "uard_sh": lambda_star,
    }
    report(
        "  uard " + " ".join(
            "%g:%.3f" % (lam, dev_score("uard", lam))
            for lam in LAMS
        ) + " -> frozen lambda*=%g" % lambda_star
    )

    rng = np.random.default_rng(a.seed)

    def bootstrap(values):
        values = np.asarray(values, dtype=float)
        n = len(values)
        if n == 0:
            return float("nan"), float("nan"), float("nan")
        samples = np.sort([
            values[rng.integers(0, n, n)].mean()
            for _ in range(a.B)
        ])
        lower_index = max(0, int(0.025 * a.B))
        upper_index = min(a.B - 1, int(0.975 * a.B) - 1)
        return values.mean(), samples[lower_index], samples[upper_index]

    def make_table(problem_list, visible_only, title, primary=False):
        report(
            "\n%s (n=%d; exploratory 95%% bootstrap intervals over problems)"
            % (title, len(problem_list))
        )
        if not problem_list:
            report("  no eligible problems")
            return

        values = {
            method: np.array([
                method_value(problem_id, method, 0.0, visible_only)
                for problem_id in problem_list
            ], dtype=float)
            for method in ("random", "visible_random", "majority")
        }
        for method in ("uard", "uard_sm", "uard_sh"):
            values[method] = np.array([
                method_value(
                    problem_id, method, lambda_by_method[method], visible_only
                )
                for problem_id in problem_list
            ], dtype=float)

        if visible_only:
            values.pop("visible_random")

        for method, method_values in values.items():
            mean, lower, upper = bootstrap(method_values)
            label = (
                "random (= visible_random)"
                if visible_only and method == "random"
                else method
            )
            report(
                "  %-28s %.3f [%.3f, %.3f]"
                % (label, mean, lower, upper)
            )

        if not visible_only:
            fallbacks = sum(
                len(visible_indices(problem_id)) == 0
                for problem_id in problem_list
            )
            report(
                "  visible_random fallback: %d/%d problems (%.1f%%)"
                % (
                    fallbacks, len(problem_list),
                    100 * fallbacks / len(problem_list),
                )
            )

        report("  paired differences:")
        comparison_methods = (
            ("random", "uard_sm", "uard_sh")
            if visible_only
            else ("random", "visible_random", "uard_sm", "uard_sh")
        )
        for method in comparison_methods:
            mean, lower, upper = bootstrap(values["uard"] - values[method])
            report(
                "    uard - %-14s %+.3f [%+.3f, %+.3f]"
                % (method, mean, lower, upper)
            )

        mean, lower, upper = bootstrap(values["uard"] - values["majority"])
        report(
            "    uard - majority %s %+.3f [%+.3f, %+.3f] -> %s"
            % (
                "(PRIMARY)" if primary else "",
                mean, lower, upper,
                "CI excludes 0" if lower > 0 or upper < 0 else "CI includes 0",
            )
        )

    if PV:
        make_table(
            informative_eval, True,
            "PRIMARY (Setting B): visible-pass candidates only, complete sets, mixed-correctness EVAL",
            primary=True,
        )
        make_table(
            [p for p in eval_problems if len(visible_indices(p)) >= 1], True,
            "ALL-PROBLEM OUTCOME (Setting B): same EVAL problems with >=1 visible-pass candidate, no mixed filter",
        )
        make_table(
            [p for p in eval_problems if informative(p)], False,
            "SECONDARY: all candidates, complete sets, mixed-correctness EVAL (visible tests are a free filter here)",
        )
    else:
        make_table(
            informative_eval, False,
            "PRIMARY: complete sets, mixed-correctness EVAL, all candidates",
            primary=True,
        )
        make_table(
            eval_problems, False,
            "ALL-PROBLEM OUTCOME: same complete EVAL problems, no mixed filter",
        )
        make_table(
            [p for p in eval_problems if informative(p, True)],
            True,
            "SETTING B: visible-pass candidates only",
        )
    make_table(
        [p for p in eval_sensitivity if informative(p)],
        False,
        "SENSITIVITY: complete and incomplete sets, >=2 valid candidates",
    )

    report(
        "\nINTERPRETATION: support for UARD requires a positive PRIMARY "
        "UARD-minus-majority difference with an interval excluding zero"
        + (", and no loss against random among the visible-pass candidates. " if PV else ", and no loss against visible_random. ")
        + "If lambda*=0, UARD reduces to "
        "majority. Intervals are exploratory and do not account for DEV "
        "lambda-selection uncertainty or multiple secondary comparisons."
    )

    if not a.selftest:
        report_path = a.out.replace(".jsonl", "") + "_report.txt"
        with open(report_path, "w") as f:
            f.write("\n".join(report_lines))

        log = (prior or {}).get("reanalysis_log", [])
        if prior and a.reanalyze and differences:
            log.append(
                dict(
                    when=time.strftime("%Y-%m-%d %H:%M:%S"),
                    old_config=prior.get("config"),
                    new_config=config,
                    settings_changes=differences,
                    hash_changes=hash_changes,
                )
            )

        analysis_record = dict(
            config=config,
            reanalysis_log=log,
            last_run=dict(
                when=time.strftime("%Y-%m-%d %H:%M:%S"),
                lambda_star=lambda_star,
                dev_problems=dev_problems,
                eval_problems=eval_problems,
                incomplete_problems=incomplete_problems,
                n_valid=len(records),
                n_collected=collected_count,
                data_md5=current_data_md5,
                script_md5=current_script_md5,
            ),
        )
        with open(analysis_path, "w") as f:
            json.dump(analysis_record, f, indent=2)
        print("report saved to %s" % report_path)
        print("analysis settings and hashes saved to %s" % analysis_path)


if __name__ == "__main__":
    if a.selftest:
        analyze()
    else:
        if not a.analyze_only:
            collect()
        analyze()

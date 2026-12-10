"""General interface of the RashomonLLM demo, which learns explanations for any table with a binary outcome.

The module reuses the method in `rashomonllm.py` of the reproducibility package. It registers the uploaded table as a
task, runs the Explanation-Prediction-Reflection loop under several configurations, translates every final explanation
into its rule program, and estimates the weight of each rule on the learning records. No score is reported.
"""
import ast
import json
import os
import re
import sys
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = os.environ.get("RASHOMON_DEMO_PUBLIC", "") == "1"         # the hosted page saves nothing on its server
# the LLM cache and the spending ledger of the demo, which the hosted page keeps in a temporary folder
os.environ.setdefault("RASHOMON_CACHE", tempfile.mkdtemp(prefix="rashomon_") if PUBLIC else str(HERE / "cache"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import rashomonllm as R  # noqa: E402

TASK = "demo"
EXAMPLES = HERE / "examples"
RESULTS = HERE / "results"
REPLAY = HERE / "replay" / "answers.json"      # saved model answers of one run on the example table
REPLAY_SIZE = dict(n_runs=3, rounds=2, rows=60)
REPLAY_VALID = 200


# ---------------------------------------------------------------------------
# Check of the rule programs before they are executed
# ---------------------------------------------------------------------------
_FUNCTIONS = {"min", "max", "abs", "float", "int", "str", "len", "range", "isinstance", "list", "dict", "round", "sum",
              "any", "all", "enumerate", "zip", "sorted", "set", "bool", "tuple"}
_METHODS = {"get", "append", "extend", "add", "lower", "upper", "strip", "lstrip", "rstrip", "startswith", "endswith",
            "replace", "split", "join", "isdigit", "items", "keys", "values", "find", "count", "index"}
_FORBIDDEN = (ast.While, ast.With, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.ClassDef, ast.Global,
              ast.Delete, ast.Yield, ast.YieldFrom, ast.Await, ast.ImportFrom)


def check_program(code):
    """Raise ValueError unless the rule program only uses plain comparisons, arithmetic, and a short list of
    functions and methods. A rule program is written by the model, so the page checks it before any execution."""
    if len(code) > 30000:
        raise ValueError("The rule program is too long.")
    tree = ast.parse(code)
    own = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN):
            raise ValueError(f"The rule program uses {type(node).__name__}.")
        if isinstance(node, ast.Import) and any(alias.name != "math" for alias in node.names):
            raise ValueError("The rule program imports a module other than math.")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(f"The rule program uses the name {node.id}.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"The rule program uses the attribute {node.attr}.")
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                allowed = f.id in _FUNCTIONS or f.id in own
            elif isinstance(f, ast.Attribute):
                allowed = f.attr in _METHODS or (isinstance(f.value, ast.Name) and f.value.id == "math")
            else:
                allowed = False
            if not allowed:
                raise ValueError(f"The rule program calls {ast.unparse(f)}.")
            if isinstance(f, ast.Name) and f.id == "range" and not all(
                    (isinstance(a, ast.Constant) and isinstance(a.value, int) and a.value <= 100000)
                    or isinstance(a, ast.Name)
                    or (isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id == "len")
                    for a in node.args):
                raise ValueError("The rule program loops over a very long range.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and not (
                isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float))
                and abs(node.right.value) <= 6):
            raise ValueError("The rule program raises a number to a large power.")


_compile_program = R.compile_program
_compile_lock = threading.Lock()      # the parser of Python 3.11 can fail when several threads parse at once


def _checked_compile(code):
    with _compile_lock:
        check_program(code)
        return _compile_program(code)


R.compile_program = _checked_compile      # every execution path of the method goes through the check


# ---------------------------------------------------------------------------
# LLM client for OpenAI and for any endpoint that follows the OpenAI chat format
# ---------------------------------------------------------------------------
def _answers_as_logprobs(text):
    """Answers of the form k:d as certain predictions, for models that return no token probabilities."""
    return [{"t": f":{d}", "top": {f":{d}": 0.0}} for _, d in re.findall(r"(\d+)\s*:\s*([01])\b", text)]


class _Provider(str):
    """A provider label that has its own entry in the table of spending caps, so that every model object keeps its
    own cap when several visitors use the page at once. It still compares equal to the plain label."""
    __hash__ = object.__hash__


class DemoLLM(R.LLM):
    """Chat model behind an API key. `base_url=None` is OpenAI, and any other value is an OpenAI-compatible
    endpoint, such as a hosted open-source model. The spending of this object is capped at `cap_usd`."""

    def __init__(self, model, api_key, base_url=None, price=(0.0, 0.0), cap_usd=5.0, logprobs=True, no_think=False,
                 timeout=180):
        self.timeout = timeout
        self.provider = _Provider("openai" if not base_url else "demo")
        self.model, self.api_key, self.base_url = model, api_key, base_url or None
        self.logprobs, self.no_think = logprobs, no_think
        self._client = None
        R.CAP_USD[self.provider] = float(cap_usd)
        weakref.finalize(self, R.CAP_USD.pop, self.provider, None)
        R.PRICES.setdefault(model, tuple(price))
        self._spent = 0.0                                  # the cap applies to the calls of this model object

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=2, timeout=self.timeout)
        return self._client

    def check(self):
        """One short call, so that a wrong key or endpoint is reported before a run starts."""
        try:
            self.client.chat.completions.create(model=self.model, max_tokens=5,
                                                messages=[{"role": "user", "content": "Reply with OK."}])
            return None
        except Exception as exc:
            return f"{type(exc).__name__}: {str(exc)[:300]}"

    def chat(self, user, **kw):
        wanted = kw.get("logprobs", False)
        if self.no_think:
            user = user + " /no_think"
        if wanted and not self.logprobs:
            kw.update(logprobs=False, top_logprobs=0)
        out = dict(super().chat(user, **kw))
        out["text"] = re.sub(r"<think>.*?</think>", "", out["text"], flags=re.S).strip()
        if wanted and not out.get("logprobs"):
            out["logprobs"] = _answers_as_logprobs(out["text"])
        return out

    def spent(self):
        return float(self._spent)


# ---------------------------------------------------------------------------
# Replay of a saved run, which needs no key
# ---------------------------------------------------------------------------
_replay_lock, _replay_loaded = threading.Lock(), []


def replay_available():
    return REPLAY.is_file()


def replay_llm():
    """A model object that answers from the saved answers of one run of Qwen3-8B on the example table. Its spending
    cap is zero, so that a prompt outside the saved run raises CapExceeded and no API call is ever made."""
    with _replay_lock:
        if not _replay_loaded:
            with REPLAY.open(encoding="utf-8") as stream:
                answers = json.load(stream)
            con = R._db()
            con.executemany("INSERT OR IGNORE INTO c VALUES (?,?)", list(answers.items()))
            con.commit()
            _replay_loaded.append(len(answers))
    return DemoLLM(model=R.TINKER_MODEL, api_key="replay", base_url=R.TINKER_BASE_URL, cap_usd=0.0, logprobs=True,
                   no_think=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def example_table(n=4000):
    """Synthetic data with known rules, which serve as an example without an upload."""
    import data as D
    return D.make_synthetic(n).drop(columns=["id", "p_true"]), "y"


def candidate_features(table, target, limit=40):
    """All columns except the outcome and columns that identify single records."""
    cols = []
    for c in table.columns:
        if c == target:
            continue
        distinct = table[c].nunique(dropna=True)
        if distinct <= 1 or (table[c].dtype == object and distinct > 0.9 * len(table)):
            continue
        cols.append(c)
    return cols[:limit]


def prepare(table, target, positive, features, n_valid=200, max_rows=20000, seed=0):
    """Register the table as the task of the demo. Returns the learning records and the validation records, where
    the outcome is 1 for the value `positive` and 0 otherwise."""
    df = table[list(features) + [target]].dropna(subset=[target]).copy()
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    df[target] = (df[target].astype(str) == str(positive)).astype(int)
    df = df.reset_index(drop=True)
    y = df[target].values
    if y.min() == y.max():
        raise ValueError("The outcome column needs two different values.")
    rng, mask = np.random.default_rng(seed), np.zeros(len(df), bool)
    for value in (0, 1):                                   # 20% of each class forms the validation records
        idx = rng.permutation(np.flatnonzero(y == value))
        mask[idx[:max(1, int(round(0.2 * len(idx))))]] = True
    learn, valid = df[~mask], df[mask]
    if len(valid) > n_valid:
        valid = valid.sample(n_valid, random_state=seed)
    if valid[target].nunique() < 2 or len(learn) < 20:
        raise ValueError("The table is too small, or one of the two outcome values is too rare.")
    R.TASKS[TASK] = dict(kind="binary", target=target, features=list(features), unit="record", noun="records",
                         target_text=f"the binary outcome {target}, where {target}=1 stands for the value {positive}",
                         question=f"has {target}=1 (1 for Yes, 0 for No)", batch=20)
    return learn, valid


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------
def learn(llm, learn_set, valid, n_runs=3, rounds=2, rows=60, progress=None, max_weight_records=20000):
    """Learn the explanation set and its weighted summary. `progress(stage, done, total)` is called as the work
    advances, with the stages "templates", "runs", "programs", and "weights"."""
    say = progress or (lambda *args: None)
    features, t0 = R.task_features(TASK), time.time()
    say("templates", 0, n_runs)
    templates = R.make_templates(llm, n_runs, TASK)
    rows = min(rows, len(learn_set))
    finished = [None] * n_runs
    with ThreadPoolExecutor(max_workers=min(6, n_runs)) as pool:
        jobs = {pool.submit(R.epr_run_v3, llm, llm, TASK, i, templates[i], learn_set, valid, rows_per_batch=rows,
                            iters=rounds, rng_seed=i): i for i in range(n_runs)}
        for done, job in enumerate(as_completed(jobs), 1):
            finished[jobs[job]] = job.result()
            say("runs", done, n_runs)
    runs = []
    for k, r in enumerate(finished, 1):
        code = R.rule_program(llm, TASK, r["final"], features, tag=f"{TASK}:program", examples=learn_set)
        runs.append(dict(run_id=r["run_id"], template=r["template"], dropped_features=r["dropped"],
                         trajectory=[dict(round=x["iter"], explanation=x["explanation"], accepted=bool(x["accepted"]))
                                     for x in r["trajectory"]],
                         explanation=r["final"], program=code))
        say("programs", k, n_runs)
    say("weights", n_runs, n_runs)
    weight_set = learn_set if len(learn_set) <= max_weight_records else learn_set.sample(max_weight_records,
                                                                                         random_state=3)
    data = dict(F=features, LS=weight_set, VA=valid)
    X, meta = R.indicators(TASK, runs, data, splits=("LS", "VA"))
    task = R.TASKS[TASK]
    return dict(target=task["target"], features=features, runs=runs, rules=_weighted_rules(X, meta, data),
                records=R.records(valid, features, 0, 200), model=llm.model,
                size=dict(runs=n_runs, rounds=rounds, records_per_batch=rows, validation_records=len(valid),
                          learning_records=len(learn_set)),
                minutes=(time.time() - t0) / 60)


def _weighted_rules(X, meta, data, top=30):
    """Every rule with the direction that its explanation states (1 raises, -1 lowers), its weight in the model of
    all rules, and its weight in the model that keeps at most `top` rules."""
    if not meta:
        return []
    full = R.fit_weights(TASK, X, data)["coef"]
    try:
        kept = R.fit_weights(TASK, X, data, sparse_size=top)["coef"]
    except ValueError:                                     # no penalty on the path keeps between 1 and `top` rules
        kept = np.zeros_like(full)
        order = np.argsort(-np.abs(full))[:top]
        kept[order] = full[order]
    return [dict(run=m["run"], rule=m["rule"], text=m["text"], stated=float(m["stated_sign"]),
                 weight=float(full[i]), top_weight=float(kept[i])) for i, m in enumerate(meta)]


# ---------------------------------------------------------------------------
# Reading a result
# ---------------------------------------------------------------------------
def top_rules(result):
    """The rules of the readable summary, from the largest weight down."""
    rules = [r for r in result["rules"] if abs(r["top_weight"]) > 1e-8]
    return sorted(rules, key=lambda r: -abs(r["top_weight"]))


def applicable_rules(result, record):
    """The rules whose conditions the record satisfies, with their weights."""
    fired = {}
    for run in result["runs"]:
        try:
            _, numbers = R.compile_program(run["program"])(dict(record))
            fired[run["run_id"]] = {int(n) for n in numbers}
        except Exception:
            fired[run["run_id"]] = set()
    rules = [r for r in result["rules"] if r["rule"] in fired.get(r["run"], ())]
    return sorted(rules, key=lambda r: -abs(r["weight"]))


def revision(before, after):
    """The rules of `after` as (number, text, status), where the status is kept, revised, or new in comparison with
    `before`, followed by the rules that were removed."""
    old, new = R.rule_texts(before), R.rule_texts(after)
    old_texts = set(old.values())
    marked = [(n, text, "kept" if text in old_texts else ("revised" if n in old else "new"))
              for n, text in sorted(new.items())]
    kept_texts = set(new.values())
    marked += [(n, text, "removed") for n, text in sorted(old.items()) if n not in new and text not in kept_texts]
    return marked


def short_rule(text):
    """The statement and the condition of a rule for display in a table, without the strength and the notes that
    some models append."""
    text = re.sub(r"[*`]", "", text)
    text = re.sub(r"^\s*Rule\s*\d*\s*:\s*", "", text)
    text = re.split(r"\s-\s(?:Strength|Observation|This rule)\b", text)[0]
    text = re.sub(r"\s*(?:→|->)\s*strength\s*=\s*[+-]?\d+", "", text)
    text = re.sub(r"\s*\(strength\s*[:=]?\s*[+-]?\d+\)", "", text, flags=re.I)
    text = re.sub(r"\s*-\s*Condition:\s*", ". Condition: ", text)
    return re.sub(r"\s+", " ", text).strip()


def rule_parts(text):
    """A rule as (statement, condition) for display, where the condition is empty when the rule is one sentence."""
    text = short_rule(text)
    for pattern in (r"^(.{3,80}?)\.\s*Condition:\s*(.+)$", r"^(.{3,80}?)\s+-\s+(.+)$", r"^(.{3,60}?):\s+-?\s*(.+)$"):
        m = re.match(pattern, text)
        if m:
            return m.group(1).strip(), m.group(2).strip()
    return text, ""


def rules_as_text(result):
    lines = [f"Outcome: {result['target']}", f"Model: {result['model']}", "", "Weighted summary (at most 30 rules)"]
    for k, r in enumerate(top_rules(result), 1):
        lines.append(f"{k}. {r['text']} (weight {r['top_weight']:+.2f}, run {r['run'] + 1})")
    for run in result["runs"]:
        lines += ["", f"Explanation of run {run['run_id'] + 1}", run["explanation"]]
    return "\n".join(lines) + "\n"


def save(result, name):
    if PUBLIC:
        raise RuntimeError("The hosted page does not save results.")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / (re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") + ".json")
    path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return path


def saved_results():
    """The examples that come with the demo, followed by the results saved on this machine."""
    return [p for folder in (EXAMPLES, RESULTS) if folder.is_dir() for p in sorted(folder.glob("*.json"))]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

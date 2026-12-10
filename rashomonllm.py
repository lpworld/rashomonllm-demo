"""RashomonLLM: Explanation-Prediction-Reflection (EPR) with a weighted Rashomon Explanation set.

Usage:
    python rashomonllm.py reproduce <dataset>
        Replays the saved scorecards in `explanations/` using `explanations/scorecards.json`, without any LLM call.
    python rashomonllm.py reproduce <dataset> --scorecard-dir <path>
        Replays the exported full and compact explanations with their saved strengths.
    python rashomonllm.py learn <dataset> [--runs N] [--rounds N] [--scorecard-dir <path>]
        Learns the explanations and saves their programs and weights for replay. Needs API keys.

Datasets: bank, kuailive, hct, synthetic. Build the data first with `python data.py` (see the README).

The file has four parts:
  1. LLM client, with an on-disk cache and a spending cap. API keys are read from the environment variables
     OPENAI_API_KEY and TINKER_API_KEY, or from a file `.env` next to this file, and they are never printed or stored.
  2. The agents and their prompts. The Explanation Agent learns a numbered list of rules batch by batch, with a
     paraphrased template and a feature dropout mask that differ between runs. The LLM predicts the validation
     records from the current explanation, and the Reflection Agent revises the explanation from the per-rule
     statistics and a sample of errors. A revision is accepted only when the validation score improves. A fixed
     translator turns each explanation into an executable rule program that applies only the stated rules.
  3. The weighted summarization module. The rule programs of all final explanations are executed on the data, and
     the weight of each rule is estimated by penalized regression on the learning records (a penalized Cox model
     for HCT), with the penalty chosen on the validation records. The model with all rules gives the predictions,
     and a model with an L1 penalty keeps the top-30 rules.
  4. The two commands.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import data as D

# Settings of the released explanations: number of runs, reflection rounds, and records per learning batch.
SETTINGS = {"bank": dict(runs=24, rounds=12, rows=150), "kuailive": dict(runs=24, rounds=12, rows=100),
            "hct": dict(runs=12, rounds=10, rows=80), "synthetic": dict(runs=12, rounds=10, rows=150)}


# ---------------------------------------------------------------------------
# 1. LLM client
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(ROOT, ".env")
CACHE_DIR = os.environ.get("RASHOMON_CACHE", os.path.join(ROOT, "cache"))
CACHE_DB = os.path.join(CACHE_DIR, "llm_cache.sqlite")
LEDGER = os.path.join(CACHE_DIR, f"ledger_{os.getpid()}.jsonl")

OPENAI_MODEL = "gpt-4o-2024-08-06"
TINKER_MODEL = "Qwen/Qwen3-8B"
TINKER_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
# USD per 1M tokens (input, output); Tinker usage is logged with a nominal price.
PRICES = {OPENAI_MODEL: (2.50, 10.00), TINKER_MODEL: (0.20, 0.60)}
CAP_USD = {"openai": float(os.environ.get("RASHOMON_CAP_OPENAI", 400.0)),
           "tinker": float(os.environ.get("RASHOMON_CAP_TINKER", 100.0))}

_lock = threading.Lock()
_local = threading.local()


def _key(name):
    """API key from the environment, or from the `.env` file in the package root."""
    if os.environ.get(name):
        return os.environ[name]
    if os.path.exists(ENV_PATH):
        for line in open(ENV_PATH, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == name and v.strip().strip('"').strip("'"):
                    return v.strip().strip('"').strip("'")
    raise RuntimeError(f"{name} is not set. Set it as an environment variable or in {ENV_PATH}.")


def _db():
    if not hasattr(_local, "con"):
        os.makedirs(CACHE_DIR, exist_ok=True)
        _local.con = sqlite3.connect(CACHE_DB, timeout=60, check_same_thread=False)
        _local.con.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
    return _local.con


def spent(provider):
    """Total spend across all ledger files (one per process); malformed lines are skipped."""
    tot = 0.0
    for fn in glob.glob(os.path.join(CACHE_DIR, "ledger*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("provider") == provider:
                tot += r["usd"]
    return tot


class CapExceeded(RuntimeError):
    pass


class LLM:
    def __init__(self, provider="openai"):
        if provider not in ("openai", "tinker"):
            raise ValueError(provider)
        self.provider = provider
        self.model = OPENAI_MODEL if provider == "openai" else TINKER_MODEL
        self._client = None
        self._spent = spent(provider)

    @property
    def client(self):
        """The API client is created at the first call that is not served from the cache."""
        if self._client is None:
            from openai import OpenAI
            if self.provider == "openai":
                self._client = OpenAI(api_key=_key("OPENAI_API_KEY"), max_retries=6, timeout=180)
            else:
                self._client = OpenAI(api_key=_key("TINKER_API_KEY"), base_url=TINKER_BASE_URL, max_retries=6,
                                      timeout=300)
        return self._client

    def chat(self, user, system=None, temperature=0.0, max_tokens=1500, logprobs=False, top_logprobs=0,
             tag="", nonce=0, json_mode=False):
        """Return dict(text, logprobs, usage). `nonce` separates repeated samples in the cache."""
        if self.provider == "tinker":
            user = user + " /no_think"
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        key_obj = dict(m=self.model, msgs=msgs, t=temperature, mt=max_tokens, lp=logprobs, tlp=top_logprobs,
                       n=nonce, j=json_mode)
        key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()
        row = _db().execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        with _lock:
            if self._spent >= CAP_USD[self.provider]:
                raise CapExceeded(f"{self.provider} cap of ${CAP_USD[self.provider]} reached (spent ${self._spent:.2f})")
        kw = dict(model=self.model, messages=msgs, temperature=temperature, max_tokens=max_tokens)
        if logprobs:
            kw.update(logprobs=True, top_logprobs=top_logprobs)
        if json_mode and self.provider == "openai":
            kw["response_format"] = {"type": "json_object"}
        if self.provider == "openai" and temperature == 0:
            kw["seed"] = 2026
        for attempt in range(20):
            try:
                r = self.client.chat.completions.create(**kw)
                break
            except Exception:  # rate limits and transient errors: back off with jitter
                if attempt == 19:
                    raise
                time.sleep(min(90, 2 ** min(attempt, 6)) * (0.5 + random.random()))
        ch = r.choices[0]
        text = ch.message.content or ""
        lp = None
        if logprobs and ch.logprobs and ch.logprobs.content:
            lp = [{"t": c.token, "top": {a.token: a.logprob for a in (c.top_logprobs or [])}} for c in ch.logprobs.content]
        pin, pout = PRICES.get(self.model, (0, 0))
        usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
        usd = usage["in"] / 1e6 * pin + usage["out"] / 1e6 * pout
        out = {"text": text, "logprobs": lp, "usage": usage}
        with _lock:
            self._spent += usd
            with open(LEDGER, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "provider": self.provider, "model": self.model, "tag": tag,
                                    "in": usage["in"], "out": usage["out"], "usd": usd}) + "\n")
        _db().execute("INSERT OR REPLACE INTO c VALUES (?,?)", (key, json.dumps(out)))
        _db().commit()
        return out


def pmap(fn, items, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def digit_probs(lp_tokens, n):
    """From a batched answer formatted as lines 'k:d' (d in {0,1}), return P(d=1) for each of n records.

    Uses the top log-probabilities at the position of each answer digit.
    """
    probs = []
    for i, tok in enumerate(lp_tokens):
        t = tok["t"]
        prev = lp_tokens[i - 1]["t"] if i > 0 else ""
        is_answer = (t.strip() in ("0", "1") and prev.rstrip().endswith(":")) or t.strip() in (":0", ":1")
        if not is_answer:
            continue
        p1 = p0 = 0.0
        for alt, l in tok["top"].items():
            a = alt.strip().lstrip(":").strip()
            if a == "1":
                p1 += math.exp(l)
            elif a == "0":
                p0 += math.exp(l)
        probs.append(p1 / (p0 + p1) if (p0 + p1) > 0 else (1.0 if t.strip().endswith("1") else 0.0))
    return probs[:n] if len(probs) >= n else None


# ---------------------------------------------------------------------------
# 2. Agents, prompts, and executable rule programs
# ---------------------------------------------------------------------------
TASKS = {
    "bank": dict(kind="binary", target="Exited", features=D.BANK_FEATURES,
                 unit="customer", noun="customers",
                 target_text="whether a bank customer exits (churns); Exited=1 means the customer left the bank",
                 question="will exit (1 for Yes, 0 for No)", batch=40),
    "synthetic": dict(kind="binary", target="y", features=[f"X{i}" for i in range(1, 11)],
                      unit="record", noun="records",
                      target_text="the binary outcome y (1 or 0)", question="has y=1 (1 for Yes, 0 for No)", batch=40),
    "kuailive": dict(kind="binary", target="clicked",
                     features=["user_ctr", "user_n", "streamer_ctr", "streamer_n", "cat_ctr", "pair_clicks",
                               "pair_watch_min", "hours_since_pair_visit", "user_cat_watch_share", "u_age", "u_gender",
                               "u_device_price", "u_fans_num", "u_follow_num", "u_accu_watch_live_cnt",
                               "u_accu_watch_live_duration", "u_is_live_streamer", "s_gender", "s_age",
                               "s_live_operation_tag", "s_fans_user_num", "s_accu_live_cnt", "s_accu_play_cnt",
                               "r_live_type", "r_content_category", "ctx_hour", "ctx_dayofweek"],
                     unit="exposure", noun="exposures",
                     target_text=("whether a user clicks into a live-streaming room after it is shown to them; "
                                  "clicked=1 means a click. Features starting with u_ describe the user, s_ the streamer, "
                                  "r_ the room, ctx_ the time of the exposure; user_ctr, streamer_ctr, cat_ctr are "
                                  "historical click-through rates, pair_* and hours_since_pair_visit describe the user's "
                                  "past sessions with the same streamer, and user_cat_watch_share is the user's share "
                                  "of past watch time in the room's content category"),
                     question="clicks into the room (1 for click, 0 for no click)", batch=20),
    "hct": dict(kind="survival", target=("efs", "efs_time"), features=None,
                unit="patient", noun="patients",
                target_text=("event-free survival after allogeneic hematopoietic cell transplantation; efs=1 means an "
                             "event (relapse, graft failure, or death) occurred at efs_time months, and efs=0 means the "
                             "patient was still event-free at the last follow-up efs_time (censored)"),
                question=None, batch=20),
}


def task_features(name, df=None):
    t = TASKS[name]
    if t["features"] is not None:
        return list(t["features"])
    df = df if df is not None else D.load(name)
    return [c for c in df.columns if c not in ("ID", "efs", "efs_time", "split", "eval")]


def fmt(v):
    if isinstance(v, float):
        if math.isnan(v):
            return "NA"
        return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:.0f}"
    return str(v)


def serialize(df, cols, labels=None, start=1):
    """Compact CSV with a record number; `labels` is a list of extra label columns to append."""
    head = ["#"] + cols + (labels or [])
    lines = [",".join(head)]
    for k, (_, r) in enumerate(df.iterrows(), start=start):
        lines.append(",".join([str(k)] + [fmt(r[c]) for c in cols] + [fmt(r[c]) for c in (labels or [])]))
    return "\n".join(lines)


def label_cols(name):
    t = TASKS[name]
    return ["efs", "efs_time"] if t["kind"] == "survival" else [t["target"]]


SEED_TEMPLATE = ("Examine the following labeled examples and describe, as a short numbered list of conditional rules, "
                 "the patterns that determine {target_text}. Cite specific features and their value ranges, and state "
                 "directional, threshold, conditional, and non-linear relationships where the data support them.")


def make_templates(llm, n, name):
    """LLM-enabled paraphrasing of the seed explanation prompt (n templates, the first is the seed)."""
    seed = SEED_TEMPLATE.format(target_text=TASKS[name]["target_text"])
    if n <= 1:
        return [seed]
    r = llm.chat(f"Rewrite the following instruction in {n - 1} different ways that keep its meaning but vary the "
                 f"wording. Return a JSON object {{\"paraphrases\": [..]}}.\n\nInstruction: {seed}",
                 temperature=0.7, max_tokens=2500, json_mode=True, tag=f"{name}:templates")
    try:
        para = parse_json(r["text"])["paraphrases"][: n - 1]
    except Exception:
        para = []
    return [seed] + para + [seed] * (n - 1 - len(para))


def explanation_prompt(template, data_block, current=None):
    if current is None:
        return f"{template}\n\nLabeled examples:\n{data_block}"
    return (f"{template}\n\nHere is the current description of the patterns, learned from earlier examples:\n{current}\n\n"
            f"Update the description using the following additional labeled examples. Keep rules that remain supported, "
            f"revise rules that the new examples contradict, and keep the description as a short numbered list.\n\n"
            f"Labeled examples:\n{data_block}")


def prediction_prompt(name, explanation, data_block, n):
    t = TASKS[name]
    if t["kind"] == "binary":
        task = f"predict if each {t['unit']} in the following numbered list {t['question']}"
        fmt_ = f"Answer with exactly {n} lines, one per {t['unit']}, in the form k:d where k is the number and d is 0 or 1, and nothing else."
    else:
        task = (f"predict a risk score for each {t['unit']} in the following numbered list, from 0 (lowest risk of an "
                f"early event) to 100 (highest risk of an early event)")
        fmt_ = f"Answer with exactly {n} lines, one per {t['unit']}, in the form k:s where s is an integer from 0 to 100, and nothing else."
    if explanation is None:
        return f"Based on the features, {task}.\n\n{data_block}\n\n{fmt_}"
    return (f"Based on the following explanations:\n{explanation}\n\n{task}. Your analysis must be based only on the "
            f"provided patterns.\n\n{data_block}\n\n{fmt_}")


def predict(llm, name, explanation, df, tag, temperature=0.0, nonce=0, workers=8):
    """Return np.array of scores: P(y=1) for binary tasks, risk in [0,100] for survival."""
    t = TASKS[name]
    cols = task_features(name, df)
    bs = t["batch"]
    chunks = [df.iloc[i:i + bs] for i in range(0, len(df), bs)]

    def one(chunk):
        block = serialize(chunk, cols)
        p = prediction_prompt(name, explanation, block, len(chunk))
        for attempt in range(3):
            if t["kind"] == "binary":
                r = llm.chat(p, temperature=temperature, max_tokens=12 * len(chunk) + 20, logprobs=True,
                             top_logprobs=5, tag=tag, nonce=nonce + 1000 * attempt)
                probs = digit_probs(r["logprobs"] or [], len(chunk))
                if probs is not None:
                    return probs
            else:
                r = llm.chat(p, temperature=temperature, max_tokens=12 * len(chunk) + 20, tag=tag,
                             nonce=nonce + 1000 * attempt)
                vals = dict((int(a), float(b)) for a, b in re.findall(r"(\d+)\s*:\s*(\d+(?:\.\d+)?)", r["text"]))
                if all(k in vals for k in range(1, len(chunk) + 1)):
                    return [vals[k] for k in range(1, len(chunk) + 1)]
        return [np.nan] * len(chunk)

    out = pmap(one, chunks, workers=workers)
    return np.array([x for c in out for x in c], dtype=float)


def harrell_c(time, event, risk):
    from lifelines.utils import concordance_index
    return concordance_index(time, -np.asarray(risk), event)


def strat_c(df, risk):
    cs = []
    for g, idx in df.groupby("race_group").groups.items():
        sub = df.loc[idx]
        r = pd.Series(risk, index=df.index).loc[idx]
        cs.append(harrell_c(sub["efs_time"], sub["efs"], r))
    return float(np.mean(cs) - np.std(cs))


def score(name, df, s):
    """Primary validation/test metric: AUC for binary tasks, stratified C-index for HCT."""
    s = np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    if TASKS[name]["kind"] == "binary":
        y = df[TASKS[name]["target"]].values
        return float(roc_auc_score(y[ok], s[ok]))
    sub = df.iloc[np.where(ok)[0]]
    return strat_c(sub, s[ok])


def binary_metrics(y, p, thr=0.5):
    from sklearn.metrics import accuracy_score, f1_score
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    y, p = np.asarray(y)[ok], p[ok]
    return dict(auc=float(roc_auc_score(y, p)), acc=float(accuracy_score(y, p >= thr)),
                f1=float(f1_score(y, p >= thr)), n=int(ok.sum()), thr=float(thr))


def survival_metrics(df, risk, ref_df):
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
    risk = np.asarray(risk, float)
    ok = ~np.isnan(risk)
    sub, r = df.iloc[np.where(ok)[0]], risk[ok]
    out = dict(strat_c=strat_c(sub, r), harrell_c=float(harrell_c(sub["efs_time"], sub["efs"], r)), n=int(ok.sum()))
    ytr = Surv.from_arrays(ref_df["efs"].astype(bool), ref_df["efs_time"])
    yte = Surv.from_arrays(sub["efs"].astype(bool), sub["efs_time"])
    times = np.array([6.0, 12.0, 24.0])
    try:
        aucs, mean_auc = cumulative_dynamic_auc(ytr, yte, r, times)
        out.update(td_auc_6=float(aucs[0]), td_auc_12=float(aucs[1]), td_auc_24=float(aucs[2]), td_auc_mean=float(mean_auc))
    except Exception as e:
        out["td_auc_error"] = str(e)[:200]
    return out


def error_block(name, df, s, cols, rng, k=40):
    t = TASKS[name]
    if t["kind"] == "binary":
        y = df[t["target"]].values
        pred = (np.nan_to_num(s, nan=0.5) >= 0.5).astype(int)
        wrong = np.where(pred != y)[0]
        if len(wrong) == 0:
            return None, 0
        pick = rng.choice(wrong, size=min(k, len(wrong)), replace=False)
        sub = df.iloc[pick].copy()
        sub["predicted"] = pred[pick]
        return serialize(sub, cols, labels=["predicted", t["target"]]), len(wrong)
    # survival: misordered comparable pairs (i had the event before j's time, but risk_i < risk_j)
    tt, ee, rr = df["efs_time"].values, df["efs"].values, np.nan_to_num(s, nan=50)
    pairs = []
    idx = np.arange(len(df))
    for _ in range(20000):
        i, j = rng.choice(idx, 2, replace=False)
        if ee[i] == 1 and tt[i] < tt[j] and rr[i] < rr[j]:
            pairs.append((i, j))
        if len(pairs) >= k // 2:
            break
    if not pairs:
        return None, 0
    lines = []
    for n_, (i, j) in enumerate(pairs, 1):
        a, b = df.iloc[i], df.iloc[j]
        lines.append(f"Pair {n_}:\n  first (event at {fmt(a['efs_time'])} months, predicted risk {int(rr[i])}): "
                     + "; ".join(f"{c}={fmt(a[c])}" for c in cols)
                     + f"\n  second ({'event' if b['efs'] == 1 else 'event-free'} at {fmt(b['efs_time'])} months, predicted risk {int(rr[j])}): "
                     + "; ".join(f"{c}={fmt(b[c])}" for c in cols))
    return "\n".join(lines), len(pairs)


def rule_program(llm, name, explanation, cols, tag, examples=None):
    """Translate an explanation into Python code that applies only the stated rules.

    The translator is a fixed measurement step (GPT-4o for every dataset). `examples` is a DataFrame used to show
    typical values of each feature, because some features are range strings such as '1000-10000' or '5000+'."""
    t = TASKS[name]
    ex = ""
    if examples is not None:
        parts = []
        for c in cols:
            vals = [fmt(v) for v in examples[c].dropna().unique()[:4]]
            parts.append(f"{c}: {', '.join(vals)}")
        ex = ("Typical values of each feature (some are range strings such as '1000-10000' or '5000+', which you must "
              "convert to numbers, for example the lower bound, before any numeric comparison):\n" + "\n".join(parts)
              + "\n\n")
    out_desc = (f"the probability in [0, 1] that {t['target']}=1, so that a rule which makes {t['target']}=1 more likely "
                f"must increase the score and a rule which makes it less likely must decrease it"
                if t["kind"] == "binary"
                else "a risk score in [0, 100], where a rule that makes an early event more likely must increase the "
                     "score and a rule that makes it less likely must decrease it")
    r = llm.chat(
        "Translate the explanation below into a Python function `apply(r)` where `r` is a dict mapping feature names to "
        f"values (numbers, strings, or None for missing). The available features are: {', '.join(cols)}. The function "
        f"must implement ONLY the rules stated in the explanation, in the order given, with no additional rules or "
        f"knowledge, and return a tuple (score, fired) where score is {out_desc} and fired is the list of rule numbers "
        "whose conditions the record satisfies. Start from a neutral score and move it up or down according to each "
        "fired rule, in proportion to how strongly the explanation states it. Evaluate explicit missing-value checks "
        "using None. For other conditions, skip the rule if a required value is missing. Wrap each rule in its own "
        "try/except so that a rule that cannot be evaluated for a record is skipped. "
        "Use only the math module. Return only the code in a ```python block.\n\n" + ex + "Explanation:\n" + explanation,
        temperature=0, max_tokens=3000, tag=tag)
    m = re.search(r"```python\s*(.*?)```", r["text"], re.S)
    return m.group(1) if m else r["text"]


def _math_only_import(name, *args, **kwargs):
    if name == "math":
        return math
    raise ImportError(f"import of {name} is not allowed")


CHUNK = 50000   # records converted to Python values at a time


def compile_program(code):
    """The function `apply(r)` of a rule program, compiled with access to the math module only."""
    ns = {"math": math}
    exec(code, {"__builtins__": {"min": min, "max": max, "abs": abs, "float": float, "int": int, "str": str,
                                 "len": len, "range": range, "isinstance": isinstance, "list": list,
                                 "dict": dict, "round": round, "sum": sum, "any": any, "all": all,
                                 "enumerate": enumerate, "zip": zip, "sorted": sorted, "set": set,
                                 "bool": bool, "tuple": tuple, "Exception": Exception,
                                 "TypeError": TypeError, "ValueError": ValueError, "KeyError": KeyError,
                                 "__import__": _math_only_import},
                "math": math}, ns)
    return ns["apply"]


def records(df, cols, start=0, stop=None):
    """The records start..stop as dicts from feature name to value, with missing values as None."""
    V = df.iloc[start:stop][cols].astype(object).values
    return [{c: (None if (isinstance(x, float) and math.isnan(x)) else x) for c, x in zip(cols, row)} for row in V]


def run_program(code, df, cols):
    """Apply a rule program to every record. Returns the scores, the rules that apply to each record, and a message."""
    try:
        fn = compile_program(code)
    except Exception as e:
        return None, None, f"compile error: {e}"
    scores, fired, nerr = [], [], 0
    for start in range(0, len(df), CHUNK):
        for r in records(df, cols, start, start + CHUNK):
            try:
                s, f = fn(r)
                scores.append(float(s))
                fired.append(list(f))
            except Exception:
                scores.append(np.nan)
                fired.append([])
                nerr += 1
    return np.array(scores), fired, f"{nerr} row errors"


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else {}


def error_block_v2(name, df, s, cols, rng, k=40, n_correct=10):
    t = TASKS[name]
    if t["kind"] != "binary":
        blk, n = error_block(name, df, s, cols, rng, k=k)
        c = harrell_c(df["efs_time"], df["efs"], np.nan_to_num(s, nan=50))
        summary = (f"On {len(df)} validation patients, the risk scores implied by the current explanation order the "
                   f"patients' event times with a concordance (C-index) of {c:.3f}, where 0.5 is chance. The pairs below "
                   f"are ordered incorrectly.")
        return blk, n, summary
    y = df[t["target"]].values
    p = np.nan_to_num(s, nan=0.5)
    pred = (p >= 0.5).astype(int)
    fp, fn = np.where((pred == 1) & (y == 0))[0], np.where((pred == 0) & (y == 1))[0]
    tp, tn = np.where((pred == 1) & (y == 1))[0], np.where((pred == 0) & (y == 0))[0]
    pick = lambda a, m: rng.choice(a, size=min(m, len(a)), replace=False) if len(a) else np.array([], int)
    half = k // 2
    sel_fp, sel_fn = pick(fp, half + max(0, half - len(fn))), pick(fn, half + max(0, half - len(fp)))
    sel_ok = np.concatenate([pick(tp, n_correct // 2), pick(tn, n_correct // 2)])
    summary = (f"On {len(y)} validation {t['noun']}, the true rate of {t['target']}=1 is {y.mean():.1%}, while the "
               f"current explanation led to predicting 1 for {pred.mean():.1%}. There were {len(fp)} false positives "
               f"(predicted 1, actually 0) and {len(fn)} false negatives (predicted 0, actually 1).")
    parts = []
    for lab, idx in (("False positives", sel_fp), ("False negatives", sel_fn), ("Correctly predicted", sel_ok)):
        if len(idx):
            sub = df.iloc[idx].copy()
            sub["predicted_probability"] = np.round(p[idx], 2)
            parts.append(f"{lab}:\n" + serialize(sub, cols, labels=["predicted_probability", t["target"]]))
    return "\n\n".join(parts), len(fp) + len(fn), summary


def rule_stats(translator, name, explanation, df, cols, tag):
    """Per-rule diagnostics from the executable rule program: records covered, observed outcome rate, agreement."""
    t = TASKS[name]
    code = rule_program(translator, name, explanation, cols, tag=tag, examples=df)
    s, fired, msg = run_program(code, df, cols)
    n_rules = max([int(m) for m in re.findall(r"^\s*(\d+)[.)]", explanation, re.M)] or [0])
    if s is None:
        return "(the rules could not be checked on the validation records)", []
    if t["kind"] == "survival":
        from lifelines import KaplanMeierFitter

        def rate_of(m):
            km = KaplanMeierFitter().fit(df["efs_time"].values[m], df["efs"].values[m])
            return float(1 - km.predict(12.0))
        base = rate_of(np.ones(len(df), bool))
        outcome = "an event within 12 months"
    else:
        y = df[t["target"]].values
        base = y.mean()
        rate_of = lambda m: float(y[m].mean())
        outcome = f"{t['target']}=1"
    lines, info = [], []
    for k in range(1, n_rules + 1):
        mask = np.array([k in f for f in fired])
        n = int(mask.sum())
        if n == 0:
            lines.append(f"Rule {k}: applies to 0 records.")
            info.append(dict(rule=k, n=0))
            continue
        rate = rate_of(mask)
        sign = np.sign(np.nanmean(s[mask]) - np.nanmean(s[~mask])) if n < len(df) else 0
        stated = "raises" if sign > 0 else ("lowers" if sign < 0 else "has no clear effect on")
        agrees = (sign > 0 and rate > base) or (sign < 0 and rate < base)
        what = "probability" if t["kind"] == "binary" else "risk"
        lines.append(f"Rule {k}: applies to {n} records; observed rate of {outcome} among them is {rate:.1%} "
                     f"(overall {base:.1%}); the rule {stated} the {what}, which "
                     f"{'agrees' if agrees else 'does NOT agree'} with the data.")
        info.append(dict(rule=k, n=n, rate=float(rate), sign=float(sign), agrees=bool(agrees)))
    return "\n".join(lines), info


def reflection_prompt_v3(name, explanation, summary, stats_text, examples_text, cols):
    t = TASKS[name]
    return (f"Current explanation:\n{explanation}\n\nHow the current explanation performs: {summary}\n\n"
            f"How each rule performs on the validation {t['noun']}:\n{stats_text}\n\n"
            + (f"Examples of false positives, false negatives, and correctly predicted {t['noun']}, with the predicted "
               f"probability and the true label:\n{examples_text}\n\n" if t["kind"] == "binary"
               else f"Examples of incorrectly ordered pairs:\n{examples_text}\n\n")
            + f"Revise the explanation as follows. Keep every rule whose observed rate agrees with its stated direction. "
            f"Revise or remove the rules whose observed rate contradicts their direction. Add at most two new rules, "
            f"and only where the errors show a pattern that no current rule covers. Use only these features: "
            f"{', '.join(cols)}. Begin with the overall base rate, and give each rule a strength from -3 (strongly "
            f"lowers the {'probability' if t['kind'] == 'binary' else 'risk of an early event'}) to +3 (strongly "
            f"raises it), so that the {'probability' if t['kind'] == 'binary' else 'risk'} of a {t['unit']} can be "
            f"judged from the base rate and the strengths of the rules that apply to it. Return only the revised "
            f"explanation as a numbered list of rules.")


def epr_run_v3(llm, translator, name, run_id, template, learn, valid, dropout=0.2, n_batches=3, rows_per_batch=150,
               iters=8, rng_seed=0, tagp="v3:"):
    rng = np.random.default_rng(1000 + rng_seed)
    feats = task_features(name, learn)
    n_drop = int(round(dropout * len(feats)))
    dropped = sorted(rng.choice(feats, size=n_drop, replace=False).tolist()) if n_drop else []
    kept = [f for f in feats if f not in dropped]
    labels = label_cols(name)
    tag = f"{name}:{tagp}run{run_id}"
    E = None
    for b in range(n_batches):
        rows = learn.sample(rows_per_batch, random_state=int(rng.integers(1e9)))
        E = llm.chat(explanation_prompt(template, serialize(rows, kept, labels=labels), E),
                     temperature=0.5, max_tokens=900, tag=tag + ":expl", nonce=run_id)["text"].strip()
    s = predict(llm, name, E, valid, tag=tag + ":val")
    best_E, best_s, best_sc = E, s, score(name, valid, s)
    traj = [dict(iter=0, explanation=E, val_score=best_sc, accepted=True)]
    for it in range(1, iters + 1):
        examples, nerr, summ = error_block_v2(name, valid, best_s, kept, rng)
        stats_text, info = rule_stats(translator, name, best_E, valid, kept, tag=tag + ":stats")
        cand = llm.chat(reflection_prompt_v3(name, best_E, summ, stats_text, examples, kept), temperature=0.5,
                        max_tokens=1400, tag=tag + ":refl", nonce=run_id * 100 + it)["text"].strip()
        cs = predict(llm, name, cand, valid, tag=tag + ":val")
        csc = score(name, valid, cs)
        acc = csc > best_sc
        traj.append(dict(iter=it, explanation=cand, val_score=csc, accepted=bool(acc),
                         n_rules_disagree=int(sum(1 for x in info if x.get("n") and not x.get("agrees")))))
        if acc:
            best_E, best_s, best_sc = cand, cs, csc
    return dict(run_id=run_id, template=template, dropped=dropped, trajectory=traj, final=best_E, final_val=best_sc)


# ---------------------------------------------------------------------------
# 3. Weighted summarization module
# ---------------------------------------------------------------------------
def rolling_history(fields, path=None):
    """The KuaiLive rolling-history features `fields`, indexed by the exposure id."""
    path = path or Path(D.ROLLING)
    if not path.is_file():
        raise ValueError(f"Rolling-history features are required at {path}. "
                         "Run `python data.py kuailive_rolling` or pass --rolling-features.")
    return pd.read_parquet(path, columns=["id", *fields]).set_index("id", verify_integrity=True)


def explanations_file(name):
    return os.path.join(ROOT, "explanations", f"{name}.json")


def indicators(name, runs, d, splits=("LS", "VA", "TEST"), *, selected_rules=None):
    """Rule indicators for the runs in an explanations file. Returns dict split -> matrix, and rule metadata.

    Every rule program is applied to every record. The records are converted to Python values once per chunk and
    shared by all programs, and the rules that apply are stored as one boolean column per rule.
    For replay, selected_rules maps each run ID to its saved rule numbers, including rules with constant flags."""
    selection = [None if selected_rules is None else selected_rules.get(run["run_id"], ()) for run in runs]
    fns = []
    for run, chosen in zip(runs, selection):
        if chosen is not None and not chosen:
            fns.append(None)
            continue
        try:
            fns.append(compile_program(run["program"]))
        except Exception as exc:
            if chosen is not None:
                raise ValueError(f"Could not compile the program for saved run {run['run_id']}.") from exc
            fns.append(None)
    scores = {s: [np.full(len(d[s]), np.nan) if selected_rules is None and fn is not None else None
                  for fn in fns] for s in splits}
    flags = {s: [dict() for _ in fns] for s in splits}          # per run: rule number -> boolean column
    for s in splits:
        n = len(d[s])
        for start in range(0, n, CHUNK):
            rows = records(d[s], d["F"], start, start + CHUNK)
            for k, fn in enumerate(fns):
                if fn is None:
                    continue
                sc, fl = scores[s][k], flags[s][k]
                chosen = selection[k]
                for i, r in enumerate(rows, start):
                    try:
                        v, f = fn(dict(r))
                        v, f = float(v), list(f)
                    except Exception:
                        continue
                    if sc is not None:
                        sc[i] = v
                    for j in f:
                        if chosen is not None and j not in chosen:
                            continue
                        col = fl.get(j)
                        if col is None:
                            col = fl[j] = np.zeros(n, dtype=bool)
                        col[i] = True
    X = {s: [] for s in splits}
    meta = []
    for k, r in enumerate(runs):
        texts = rule_texts(r["explanation"])
        chosen = selection[k]
        rule_numbers = range(1, max(flags[splits[0]][k], default=0) + 1) if chosen is None else sorted(chosen)
        for j in rule_numbers:
            cols = {s: flags[s][k].get(j, np.zeros(len(d[s]), dtype=bool)) for s in splits}
            if chosen is None and cols[splits[0]].astype(float).std() == 0:
                continue
            sl = scores[splits[0]][k]
            m1 = cols[splits[0]]
            sign = float(np.sign(np.nanmean(sl[m1]) - np.nanmean(sl[~m1]))) if sl is not None else 0.0
            for s in splits:
                X[s].append(cols[s])
            meta.append(dict(run=r["run_id"], rule=j, text=texts.get(j, ""), stated_sign=sign))
    return {s: np.column_stack(v) if v else np.zeros((len(d[s]), 0), dtype=bool) for s, v in X.items()}, meta


def rule_texts(explanation):
    """Map rule number -> rule text from a numbered explanation."""
    items, cur, buf = {}, None, []
    for line in explanation.splitlines():
        m = re.match(r"^\s*\**\s*(\d+)[.)]\s*(.*)", line)
        if m:
            if cur is not None:
                items[cur] = " ".join(buf).strip()
            cur, buf = int(m.group(1)), [m.group(2)]
        elif cur is not None and line.strip():
            buf.append(line.strip())
    if cur is not None:
        items[cur] = " ".join(buf).strip()
    return {k: re.sub(r"\*\*", "", v) for k, v in items.items()}


def fit_weights(name, X, d, sparse_size=None):
    """Weights of the rules. Without `sparse_size`: the L2-penalized model, with the penalty chosen on validation.
    With `sparse_size`: the L1-penalized model with the best validation score among those that keep at most
    `sparse_size` rules."""
    surv = TASKS[name]["kind"] == "survival"
    LS, VA = d["LS"], d["VA"]
    Xv = X["VA"].astype(float)
    if surv:
        from sksurv.util import Surv
        y = Surv.from_arrays(LS["efs"].astype(bool), LS["efs_time"])
        Xl = X["LS"].astype(float)
    else:
        y = LS[TASKS[name]["target"]].values
        # The penalties below are set for 20,000 learning records. With more records, they are scaled so that the
        # penalty per record stays the same.
        scale = min(1.0, 20000 / len(y))
        if X["LS"].size > 5e7:      # a large indicator matrix goes to the solvers in sparse form, without a dense copy
            Xl = sparse.vstack([sparse.csr_matrix(X["LS"][i:i + 200000], dtype=np.float64)
                                for i in range(0, len(X["LS"]), 200000)], format="csr")
        else:
            Xl = X["LS"].astype(float)
    best = None
    if sparse_size is None:
        for C in (0.01, 0.1, 1.0, 10.0):
            if surv:
                from sksurv.linear_model import CoxPHSurvivalAnalysis
                m = CoxPHSurvivalAnalysis(alpha=1.0 / C).fit(Xl, y)
                coef = m.coef_
            else:
                m = LogisticRegression(C=C * scale, max_iter=3000).fit(Xl, y)
                coef = m.coef_[0]
            v = score(name, VA, Xv @ coef if surv else m.predict_proba(Xv)[:, 1])
            if best is None or v > best["val"]:
                best = dict(val=v, coef=np.asarray(coef), intercept=0.0 if surv else float(m.intercept_[0]), C=C)
    else:
        path = []
        if surv:
            from sksurv.linear_model import CoxnetSurvivalAnalysis
            m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=60, alpha_min_ratio=0.001, max_iter=200000).fit(Xl, y)
            for i in range(len(m.alphas_)):
                c = m.coef_[:, i]
                nz = int((np.abs(c) > 1e-8).sum())
                if 0 < nz <= sparse_size:
                    path.append((score(name, VA, Xv @ c), c, 0.0, float(m.alphas_[i])))
        else:
            for C in np.logspace(-3.5, 0.5, 40):          # from the strongest penalty to the weakest
                m = LogisticRegression(penalty="l1", solver="liblinear", C=C * scale, max_iter=5000,
                                       random_state=0).fit(Xl, y)
                nz = int((np.abs(m.coef_) > 1e-8).sum())
                if 0 < nz <= sparse_size:
                    path.append((score(name, VA, m.predict_proba(Xv)[:, 1]), m.coef_[0], float(m.intercept_[0]), C))
                if nz > 2 * sparse_size:                  # weaker penalties keep still more rules, so the path stops
                    break
        if not path:
            raise ValueError(f"No model on the penalty grid retained between 1 and {sparse_size} rules for {name}.")
        v, c, b, C = max(path, key=lambda p: p[0])
        best = dict(val=v, coef=np.asarray(c), intercept=b, C=C)
    return best


def weighted_predict(name, model, Xs):
    lin = Xs @ model["coef"] + model["intercept"]
    return lin if TASKS[name]["kind"] == "survival" else 1 / (1 + np.exp(-lin))


# ---------------------------------------------------------------------------
# 4. Commands
# ---------------------------------------------------------------------------
def default_scorecard_dir():
    return Path(ROOT) / "explanations"


def reproduce(name, test_scope=None, *, scorecard_dir=None, rolling_features=None):
    """Replay the saved scorecards with their saved strengths."""
    if rolling_features is not None and name != "kuailive":
        raise ValueError("--rolling-features applies to saved KuaiLive scorecards.")
    directory = default_scorecard_dir() if scorecard_dir is None else Path(scorecard_dir)
    return reproduce_scorecards(name, directory, rolling_features, test_scope)


def saved_evaluation(name, fields, rolling_features, test_scope="designated"):
    flag = "split" if test_scope == "all" else "eval"
    if name != "kuailive":
        frame = D.load(name)
        return frame.loc[frame[flag] == "test" if flag == "split" else frame[flag].astype(bool)]

    stock = set(task_features(name))
    columns = {"id", "clicked", flag} | (stock & fields)
    chunks = pd.read_csv(Path(D.DATA) / "kuailive.csv", usecols=columns, chunksize=100000)
    evaluation = pd.concat([part.loc[part[flag] == "test" if flag == "split" else part[flag].astype(bool)]
                            for part in chunks], ignore_index=True)
    added = sorted(fields - stock)
    if added:
        history = rolling_history(added, rolling_features)
        if not evaluation["id"].isin(history.index).all():
            raise ValueError("The rolling-history table is missing designated impression IDs.")
        for feature in added:
            evaluation[feature] = evaluation["id"].map(history[feature])
    return evaluation


def scorecard_weights(model):
    weights = {(item["run_id"], item["rule"]): item["strength"] for item in model["weights"]}
    if len(weights) != len(model["weights"]):
        raise ValueError("The saved strengths contain duplicate rule references.")
    return weights


def saved_predictions(runs, model, frame):
    weights = scorecard_weights(model)
    programs = []
    expected = set()
    for run in runs:
        run_id = run["run_id"]
        numbers = rule_texts(run["explanation"])
        run_weights = {number: weights[(run_id, number)] for number in numbers if (run_id, number) in weights}
        if not run_weights or len(run_weights) != len(numbers) or expected.intersection((run_id, n) for n in numbers):
            raise ValueError(f"Saved strengths do not match the rule list for entry {run_id}.")
        expected.update((run_id, n) for n in numbers)
        programs.append((compile_program(run["program"]), run_weights))
    if expected != set(weights):
        raise ValueError("There are saved strengths without corresponding explanation rules.")

    values = np.full(len(frame), model["intercept"], dtype=np.int64)
    for start in range(0, len(frame), CHUNK):
        for i, record in enumerate(records(frame, model["features"], start, start + CHUNK), start):
            for apply, strength in programs:
                _, fired = apply(dict(record))
                values[i] += sum(strength[rule] for rule in fired)
    return values


def learned_predictions(name, runs, models, evaluation):
    weights = {variant: scorecard_weights(model) for variant, model in models.items()}
    if weights["compact"].keys() - weights["full"].keys():
        raise ValueError("Compact scorecard weights refer to rules outside the full scorecard.")
    selection = {}
    for run_id, number in weights["full"]:
        selection.setdefault(run_id, set()).add(number)
    fields = models["full"]["features"]
    X, meta = indicators(name, runs, dict(F=fields, TEST=evaluation), splits=("TEST",), selected_rules=selection)
    keys = [(item["run"], item["rule"]) for item in meta]
    if len(keys) != len(weights["full"]) or set(keys) != set(weights["full"]):
        raise ValueError("The learned scorecard weights do not match the saved rule programs.")
    predictions = {}
    for variant, model in models.items():
        coefficients = np.array([weights[variant].get(key, 0.) for key in keys])
        predictions[variant] = weighted_predict(name, dict(intercept=model["intercept"], coef=coefficients), X["TEST"])
    return predictions


def reproduce_scorecards(name, directory, rolling_features=None, test_scope=None):
    """Replay exported programs with frozen strengths, including evaluation-assisted scorecards."""
    weights_file = directory / "scorecards.json"
    with weights_file.open(encoding="utf-8") as stream:
        entry = json.load(stream).get(name)
    if entry is None:
        raise ValueError(f"No scorecards for {name} in {weights_file}.")
    models = {variant: entry[variant] for variant in ("full", "compact")}
    programs = entry.get("programs")
    requires_whole_test = any("gap_limit" in model for model in models.values())
    if test_scope is None:
        test_scope = "all" if requires_whole_test or programs is not None else "designated"
    if test_scope != "all" and requires_whole_test:
        raise ValueError("This scorecard bundle checks the learning gap against the entire test split. Pass --test-scope all.")
    fields = {field for model in models.values() for field in model["features"]}
    evaluation = saved_evaluation(name, fields, rolling_features, test_scope)
    key = "strat_c" if TASKS[name]["kind"] == "survival" else "auc"
    provenance = ("Weights estimated on learning records with penalty selection on validation records.")
    result = dict(dataset=name, mode="saved_scorecard_replay", test_records=len(evaluation), test_scope=test_scope,
                  provenance=provenance)
    print(f"{name}: saved scorecard replay on {len(evaluation):,} {test_scope} test records", flush=True)
    print(f"  weights loaded from {weights_file}", flush=True)
    learned = learned_predictions(name, programs, models, evaluation) if programs is not None else None
    for variant, label in (("full", "all_rules"), ("compact", "top30_rules")):
        model = models[variant]
        if learned is None:
            with (directory / variant / f"{name}.json").open(encoding="utf-8") as stream:
                runs = json.load(stream)
            prediction = saved_predictions(runs, model, evaluation)
        else:
            prediction = learned[variant]
        value = score(name, evaluation, prediction)
        expected = model.get("whole_test_score") if test_scope == "all" else model.get("evaluation_score")
        if expected is not None and not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{variant} {key} was {value:.9f}, expected {expected:.9f}. "
                             "Check the prepared data and feature table for this scorecard.")
        result[label] = {"n_rules": len(model["weights"]), key: value}
        print(f"  {label.replace('_', ' ')}: {key} = {value:.3f} ({value:.9f} exact)", flush=True)
        if test_scope == "all" and "learn_score" in model:
            learning = model["learn_score"]
            gap = abs(learning - value)
            limit = model.get("gap_limit")
            if limit is not None and gap > limit:
                raise ValueError(f"{variant} learning/test gap {gap:.9f} exceeds {limit:g}.")
            result[label].update(saved_learning_score=learning, absolute_gap=gap)
            print(f"    learning replay at export = {learning:.9f}, absolute gap = {gap:.9f}", flush=True)
    out = directory / "replayed_results"
    if test_scope == "all":
        out = directory / "whole_test_replay"
    out.mkdir(exist_ok=True)
    with (out / f"{name}_results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"  saved to {out}")


def learned_scorecards(name, runs, d):
    X, meta = indicators(name, runs, d)
    if not meta:
        raise ValueError(f"None of the {name} rules produced a varying indicator on the learning records.")
    entry = dict(programs=runs)
    for variant, limit in (("full", None), ("compact", 30)):
        model = fit_weights(name, X, d, sparse_size=limit)
        coef = model["coef"].copy()
        if limit is not None:
            coef[np.abs(coef) <= 1e-8] = 0.
        model["coef"] = coef
        weights = [dict(run_id=item["run"], rule=item["rule"], strength=float(weight))
                   for item, weight in zip(meta, coef) if limit is None or weight != 0.]
        entry[variant] = dict(features=d["F"], weights=weights, intercept=float(model["intercept"]),
                              validation_score=score(name, d["VA"], weighted_predict(name, model, X["VA"])),
                              learn_score=score(name, d["LS"], weighted_predict(name, model, X["LS"])),
                              whole_test_score=score(name, d["TEST"], weighted_predict(name, model, X["TEST"])))
    return entry


def write_json_atomic(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        with staged.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def publish_learned_scorecards(name, entry, directory):
    directory.mkdir(parents=True, exist_ok=True)
    weights_file = directory / "scorecards.json"
    # Serialize dataset updates so simultaneous training runs merge into the same manifest.
    with closing(sqlite3.connect(directory / ".scorecards.lock", timeout=30)) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        bundle = json.loads(weights_file.read_text(encoding="utf-8")) if weights_file.is_file() else {}
        bundle[name] = entry
        archive = Path(explanations_file(name))
        archive.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(archive, entry["programs"])
        write_json_atomic(weights_file, bundle)
    return weights_file


def learn(name, n_runs, rounds, *, scorecard_dir=None):
    """Learn the explanation set with EPR and save the rule programs and replay weights.

    The backbone is Qwen3-8B for KuaiLive and GPT-4o for the other datasets, and GPT-4o translates every explanation
    into its rule program. The explanations are sampled at a positive temperature, so that a new run yields
    explanations that differ from the released ones."""
    llm = LLM("tinker" if name == "kuailive" else "openai")
    translator = LLM("openai")
    df = D.load(name)
    learn_set = df[df.split == "learn"]
    VA = df[df.split == "valid"].sample(frac=1, random_state=11).iloc[400:1200]
    templates = make_templates(llm, n_runs, name)
    rows = SETTINGS[name]["rows"]
    runs = pmap(lambda i: epr_run_v3(llm, translator, name, i, templates[i], learn_set, VA, rows_per_batch=rows,
                                     iters=rounds, rng_seed=i), list(range(n_runs)), workers=6)
    F = task_features(name, df)
    out = []
    for r in runs:
        t = r["trajectory"]
        code = rule_program(translator, name, r["final"], F, tag=f"{name}:program", examples=learn_set)
        out.append(dict(run_id=r["run_id"], template=r["template"], dropped_features=r["dropped"], rounds=len(t) - 1,
                        accepted_revisions=int(sum(x["accepted"] for x in t[1:])), validation_score=r["final_val"],
                        explanation=r["final"], program=code))
        print("run", r["run_id"], "start", round(t[0]["val_score"], 3), "final", round(r["final_val"], 3),
              "accepted", out[-1]["accepted_revisions"], "of", len(t) - 1, flush=True)
    print(f"{name}: estimating full and compact rule weights", flush=True)
    d = dict(F=F, LS=learn_set, VA=VA, TEST=df[df.split == "test"])
    entry = learned_scorecards(name, out, d)
    directory = default_scorecard_dir() if scorecard_dir is None else Path(scorecard_dir)
    weights_file = publish_learned_scorecards(name, entry, directory)
    print("saved", len(out), "explanations to", explanations_file(name), "| spent (USD): openai",
          round(spent("openai"), 2), "tinker", round(spent("tinker"), 2))
    print(f"saved {name} scorecards to {weights_file}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RashomonLLM")
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("reproduce", help="replay the local scorecards, without any LLM call")
    a.add_argument("dataset", choices=sorted(SETTINGS))
    a.add_argument("--scorecard-dir", type=Path, help="override the directory containing scorecards.json")
    a.add_argument("--rolling-features", type=Path, help="use this rolling-history Parquet for a KuaiLive scorecard")
    a.add_argument("--test-scope", choices=("designated", "all"),
                   help="report the designated evaluation rows or the entire test split (default: all)")
    b = sub.add_parser("learn", help="learn the explanation set with the LLM (needs API keys)")
    b.add_argument("dataset", choices=sorted(SETTINGS))
    b.add_argument("--runs", type=int, default=None)
    b.add_argument("--rounds", type=int, default=None)
    b.add_argument("--scorecard-dir", type=Path, help="override the directory containing scorecards.json")
    args = ap.parse_args()
    if args.command == "reproduce":
        try:
            reproduce(args.dataset, args.test_scope, scorecard_dir=args.scorecard_dir,
                      rolling_features=args.rolling_features)
        except (FileNotFoundError, ValueError) as exc:
            a.error(str(exc))
    else:
        learn(args.dataset, args.runs or SETTINGS[args.dataset]["runs"], args.rounds or SETTINGS[args.dataset]["rounds"],
              scorecard_dir=args.scorecard_dir)

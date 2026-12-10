"""RashomonLLM demo.

Run:  python -m streamlit run app.py

The page learns natural-language explanations for a table with a binary outcome. It shows the explanation of every
run, how reflection revised it, the weighted summary of at most 30 rules, and the rules that apply to a record.
"""
import html
import json
import os

import pandas as pd
import streamlit as st

try:        # a hosting service may pass the public-mode setting as a secret
    if st.secrets.load_if_toml_exists() and "RASHOMON_DEMO_PUBLIC" in st.secrets:
        os.environ["RASHOMON_DEMO_PUBLIC"] = str(st.secrets["RASHOMON_DEMO_PUBLIC"])
except Exception:
    pass

import demo_core as core  # noqa: E402

R = core.R
st.set_page_config(page_title="RashomonLLM", page_icon="⛩️", layout="wide", initial_sidebar_state="collapsed")

PAPER_TITLE = ("All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large "
               "Language Models")
PAPER_URL = "https://arxiv.org/abs/2607.09502"
CODE_URL = "https://github.com/lpworld/rashomonllm-demo"
COLAB_URL = "https://colab.research.google.com/github/lpworld/rashomonllm-demo/blob/main/RashomonLLM_demo.ipynb"
CITATION = """@article{li2026rashomonllm,
  title={All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large Language Models},
  author={Li, Pan},
  journal={arXiv preprint arXiv:2607.09502},
  year={2026}
}"""
PRESETS = {
    "OpenAI": dict(base_url=None, model="gpt-4o-mini", key_env="OPENAI_API_KEY", logprobs=True, no_think=False,
                   price=(0.15, 0.60)),
    "Qwen3-8B on Tinker (open source)": dict(base_url=R.TINKER_BASE_URL, model=R.TINKER_MODEL,
                                             key_env="TINKER_API_KEY", logprobs=True, no_think=True,
                                             price=R.PRICES[R.TINKER_MODEL]),
    "Local model with Ollama (open source)": dict(base_url="http://localhost:11434/v1", model="qwen3:8b",
                                                  key_env=None, logprobs=False, no_think=True, price=(0.0, 0.0)),
    "Other OpenAI-compatible endpoint": dict(base_url="", model="", key_env=None, logprobs=False, no_think=False,
                                             price=(0.0, 0.0)),
}
STEPS = [("Explain", "An agent reads labeled records and writes the patterns it sees as a numbered list of rules."),
         ("Predict", "The rules are applied to validation records, which shows where the explanation fails."),
         ("Reflect", "A second agent revises the rules against these errors, and a revision is kept only when it helps."),
         ("Summarize", "The rules of all runs are executed on the data and weighted, and at most 30 of them are kept.")]
STATUS = {"kept": "Kept", "revised": "Revised", "new": "New", "removed": "Removed"}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root { --ink:#1B1B1F; --muted:#6B6A70; --line:#E4DFD5; --panel:#FFFFFF; --paper:#FBFAF7; --soft:#F1EEE7;
        --brand:#B5331E; --brand-soft:#F7E4DF; --up:#B5331E; --down:#2F4A8A; --down-soft:#E3E9F6; --ok:#2F6B4F; --warn:#9A6B12; }
html, body, .stApp, .stMarkdown, p, li, label, input, button, textarea { font-family:'Inter', system-ui, sans-serif; }
.block-container { max-width:1120px; padding-top:2.2rem; padding-bottom:4rem; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display:none; }
h1, h2, h3 { font-family:'Fraunces', Georgia, serif !important; letter-spacing:-0.01em; color:var(--ink); }
h3 { font-size:1.45rem !important; margin-top:1.6rem !important; padding-top:0.4rem; }
code, pre { font-family:'JetBrains Mono', ui-monospace, monospace !important; }
.stMarkdown :not(pre) > code, .hidden code { color:var(--ink) !important; background:var(--soft) !important; border-radius:5px; padding:1px 6px; font-size:0.84em; }
[data-testid="stDecoration"] { display:none; }
.stTabs { margin-top:1.4rem; }
.foot a, .stMarkdown a { color:var(--brand); }

.hero { padding:1.2rem 0 0.6rem 0; }
.eyebrow { font-size:0.78rem; font-weight:600; letter-spacing:0.14em; text-transform:uppercase; color:var(--brand); }
.hero-title { font-family:'Fraunces', Georgia, serif; font-size:3.6rem; font-weight:700; line-height:1.05; margin:0.35rem 0 0.7rem 0; color:var(--ink); }
.hero-title span { color:var(--brand); }
.hero-sub { font-size:1.12rem; line-height:1.65; color:#3A3A40; max-width:780px; margin:0 0 1.1rem 0; }
.hero-links { display:flex; flex-wrap:wrap; align-items:center; gap:10px; }
.btn { display:inline-block; padding:9px 18px; border-radius:999px; font-weight:600; font-size:0.92rem; text-decoration:none !important;
       border:1px solid var(--ink); color:var(--ink) !important; background:transparent; }
.btn.solid { background:var(--ink); color:#FFFFFF !important; }
.btn:hover { border-color:var(--brand); color:var(--brand) !important; }
.btn.solid:hover { background:var(--brand); color:#FFFFFF !important; }
.by { font-size:0.9rem; color:var(--muted); margin-left:6px; }

.steps { display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin:1.6rem 0 0.4rem 0; }
.step { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px 16px 14px 16px; }
.step-n { font-family:'Fraunces', Georgia, serif; font-size:1.5rem; font-weight:700; color:var(--brand); line-height:1; }
.step-t { font-weight:700; margin:8px 0 4px 0; color:var(--ink); }
.step-d { font-size:0.88rem; line-height:1.5; color:var(--muted); }

.tiles { display:grid; grid-template-columns:repeat(6, 1fr); gap:10px; margin:0.6rem 0 0.4rem 0; }
.tile { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
.tile-k { font-size:0.7rem; font-weight:600; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); }
.tile-v { font-size:1.02rem; font-weight:700; color:var(--ink); margin-top:3px; overflow-wrap:anywhere; }

.rules { background:var(--panel); border:1px solid var(--line); border-radius:14px; overflow:hidden; }
.rule { display:grid; grid-template-columns:44px minmax(0, 1fr) 118px 230px 60px; align-items:center; gap:14px; padding:14px 18px;
        border-bottom:1px solid var(--line); }
.rule:last-child { border-bottom:none; }
.rule-n { font-family:'Fraunces', Georgia, serif; font-size:1.25rem; font-weight:700; color:#B9B3A6; }
.rule-t { font-weight:600; color:var(--ink); line-height:1.4; }
.rule-d { font-size:0.88rem; color:var(--muted); line-height:1.45; margin-top:2px; }
.pill { display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; white-space:nowrap; }
.pill.up { background:var(--brand-soft); color:var(--up); }
.pill.down { background:var(--down-soft); color:var(--down); }
.pill.note { background:#F6EBD3; color:var(--warn); margin-top:5px; }
.bar { display:flex; align-items:center; gap:10px; }
.track { position:relative; flex:1; height:10px; background:var(--soft); border-radius:999px; }
.mid { position:absolute; left:50%; top:-3px; width:1px; height:16px; background:#C9C2B4; }
.fill { position:absolute; top:0; height:10px; border-radius:999px; }
.fill.up { left:50%; background:var(--up); }
.fill.down { right:50%; background:var(--down); }
.w { font-family:'JetBrains Mono', monospace; font-size:0.86rem; font-weight:500; width:48px; text-align:right; color:var(--ink); }
.run-tag { font-size:0.78rem; color:var(--muted); text-align:right; white-space:nowrap; }
.legend { font-size:0.85rem; color:var(--muted); margin:0.5rem 0 0.2rem 2px; }

.round { display:flex; align-items:center; gap:8px; margin:14px 0 6px 0; font-weight:600; font-size:0.92rem; }
.round .dot { width:9px; height:9px; border-radius:50%; background:var(--ok); }
.round.no .dot { background:#B9B3A6; }
.round .verdict { font-weight:500; color:var(--muted); }
.rev { display:flex; gap:8px; align-items:flex-start; padding:3px 0; font-size:0.86rem; line-height:1.45; color:#33333A; }
.tag { flex:none; font-size:0.66rem; font-weight:700; letter-spacing:0.05em; text-transform:uppercase; padding:2px 7px; border-radius:5px; margin-top:2px; }
.tag.kept { background:var(--soft); color:#7A766C; } .tag.revised { background:#F6EBD3; color:var(--warn); }
.tag.new { background:#DDEFE4; color:var(--ok); } .tag.removed { background:var(--brand-soft); color:var(--brand); }
.rev.removed span.txt { text-decoration:line-through; opacity:0.6; }

.chips { display:flex; flex-wrap:wrap; gap:8px; margin:0.3rem 0 0.8rem 0; }
.chip { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:6px 11px; font-size:0.86rem; }
.chip b { color:var(--muted); font-weight:600; margin-right:6px; }
.hidden { font-size:0.85rem; color:var(--muted); margin-bottom:0.5rem; }
.foot { margin-top:2.6rem; padding-top:1.2rem; border-top:1px solid var(--line); font-size:0.88rem; color:var(--muted); }
.stTabs [data-baseweb="tab"] { font-weight:600; font-size:0.98rem; }
div[data-testid="stExpander"] { border-radius:12px; }
@media (max-width: 900px) { .steps { grid-template-columns:repeat(2, 1fr); } .tiles { grid-template-columns:repeat(3, 1fr); }
  .rule { grid-template-columns:32px minmax(0, 1fr); } .rule .bar, .rule .run-tag { grid-column:2; } .hero-title { font-size:2.6rem; } }
</style>
"""


def show(markup):
    st.markdown(markup, unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text))


def hero():
    steps = "".join(f"<div class='step'><div class='step-n'>{i}</div><div class='step-t'>{t}</div>"
                    f"<div class='step-d'>{d}</div></div>" for i, (t, d) in enumerate(STEPS, 1))
    show("<div class='hero'><div class='eyebrow'>Explainable AI with Large Language Models</div>"
         "<div class='hero-title'>Rashomon<span>LLM</span></div>"
         "<p class='hero-sub'>Many different explanations can describe the same outcome about equally well. RashomonLLM "
         "learns a set of them in plain language, revises each one against its own prediction errors, and combines "
         "their rules into one weighted summary.</p>"
         f"<div class='hero-links'><a class='btn solid' href='{PAPER_URL}' target='_blank'>Read the paper</a>"
         f"<a class='btn' href='{CODE_URL}' target='_blank'>Code on GitHub</a>"
         "<span class='by'>Pan Li · arXiv:2607.09502</span></div></div>"
         f"<div class='steps'>{steps}</div>")


def plain(value):
    """A value of a record for display, where a whole number shows no decimal point and a missing value is a dash."""
    if value is None:
        return "–"
    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}" if abs(value) >= 10000 else str(int(value))
    return value


def direction(value):
    return "raises" if value > 0 else ("lowers" if value < 0 else "")


def rule_cards(rules, weight):
    """The rules as rows with a diverging bar, where a bar to the right raises the outcome and a bar to the left
    lowers it."""
    largest = max((abs(r[weight]) for r in rules), default=0) or 1.0
    rows = []
    for k, r in enumerate(rules, 1):
        title, detail = core.rule_parts(r["text"])
        way = "up" if r[weight] > 0 else "down"
        note = ""
        stated = direction(r.get("stated", 0))
        if stated and stated != direction(r[weight]):
            note = f"<br><span class='pill note'>stated: {stated}</span>"
        width = max(2.0, 50 * abs(r[weight]) / largest)
        rows.append(
            f"<div class='rule'><div class='rule-n'>{k}</div>"
            f"<div><div class='rule-t'>{esc(title)}</div>" + (f"<div class='rule-d'>{esc(detail)}</div>" if detail else "")
            + f"</div><div><span class='pill {way}'>{'↑ raises' if way == 'up' else '↓ lowers'}</span>{note}</div>"
            f"<div class='bar'><div class='track'><span class='mid'></span>"
            f"<span class='fill {way}' style='width:{width:.1f}%'></span></div><span class='w'>{r[weight]:+.2f}</span></div>"
            f"<div class='run-tag'>Run {r['run'] + 1}</div></div>")
    show(f"<div class='rules'>{''.join(rows)}</div>")


def show_revisions(run):
    current = run["trajectory"][0]["explanation"]
    for step in run["trajectory"][1:]:
        accepted = step["accepted"]
        rows = [f"<div class='round{'' if accepted else ' no'}'><span class='dot'></span>Round {step['round']}"
                f"<span class='verdict'>revision {'accepted' if accepted else 'not accepted'}</span></div>"]
        for number, text, status in core.revision(current, step["explanation"]):
            rows.append(f"<div class='rev {status}'><span class='tag {status}'>{STATUS[status]}</span>"
                        f"<span class='txt'>{number}. {esc(core.short_rule(text))}</span></div>")
        show("".join(rows))
        if accepted:
            current = step["explanation"]


def show_result(result, key):
    size, top = result["size"], core.top_rules(result)
    tiles = [("Outcome", f"{result['target']} = 1"), ("Model", result["model"].split("/")[-1]),
             ("Runs", size["runs"]), ("Reflection rounds", size["rounds"]),
             ("Learning records", f"{size['learning_records']:,}"), ("Rules", f"{len(result['rules'])} stated, {len(top)} kept")]
    show("<div class='tiles'>" + "".join(f"<div class='tile'><div class='tile-k'>{k}</div><div class='tile-v'>{esc(v)}</div></div>"
                                         for k, v in tiles) + "</div>")

    st.subheader("Weighted Summary")
    if top:
        show(f"<div class='legend'>The summary keeps {len(top)} of the {len(result['rules'])} rules that the runs state. "
             f"A bar to the right means that the rule raises the outcome {esc(result['target'])} = 1 in the learning "
             f"records, and a bar to the left means that it lowers it.</div>")
        rule_cards(top, "top_weight")
    else:
        st.write("None of the stated rules separates the records, so the summary is empty.")

    st.subheader("Explanations of the Runs")
    for tab, run in zip(st.tabs([f"Run {r['run_id'] + 1}" for r in result["runs"]]), result["runs"]):
        with tab:
            if run["dropped_features"]:
                show("<div class='hidden'>Features hidden from this run: "
                     + ", ".join(f"<code>{esc(f)}</code>" for f in run["dropped_features"]) + "</div>")
            left, right = st.columns([5, 4], gap="large")
            with left:
                st.markdown("**Final explanation**")
                with st.container(border=True):
                    st.markdown(run["explanation"])
            with right:
                st.markdown("**How reflection revised it**")
                show_revisions(run)
            with st.expander("Rule program"):
                st.code(run["program"], language="python")

    records = result["records"]
    if records:
        st.subheader("Rules That Apply to a Record")
        labels = [f"Record {i + 1}" for i in range(len(records))]
        index = labels.index(st.selectbox("Record", labels, key=f"{key}_rec"))
        show("<div class='chips'>" + "".join(f"<span class='chip'><b>{esc(f)}</b>{esc(plain(v))}</span>"
                                             for f, v in records[index].items()) + "</div>")
        applied = core.applicable_rules(result, records[index])
        if applied:
            rule_cards(applied, "weight")
        else:
            st.write("No rule applies to this record.")

    st.subheader("Download")
    a, b, _ = st.columns([1, 1, 3])
    a.download_button("Rules as text", core.rules_as_text(result), file_name="rashomonllm_rules.txt", key=f"{key}_txt",
                      use_container_width=True)
    b.download_button("Full result as JSON", json.dumps(result, indent=1, default=str),
                      file_name="rashomonllm_result.json", key=f"{key}_json", use_container_width=True)


def model_settings():
    with st.expander("Model and run size", expanded=False):
        left, right = st.columns(2, gap="large")
        with left:
            name = st.selectbox("Provider", list(PRESETS))
            preset = PRESETS[name]
            model = st.text_input("Model", preset["model"])
            base_url = preset["base_url"]
            if base_url is not None:
                base_url = st.text_input("Endpoint", base_url)
            env = preset["key_env"]
            hint = f"Uses {env} from the environment when empty" if env else "Leave empty for a local model"
            key = st.text_input("API key", type="password", placeholder=hint)
            key = key or (os.environ.get(env, "") if env else "") or ("local" if "localhost" in (base_url or "") else "")
            cap = st.number_input("Spending cap per run (US$)", min_value=0.0, value=2.0, step=0.5)
        with right:
            size = dict(n_runs=st.slider("Runs", 2, 6, 3), rounds=st.slider("Reflection rounds", 1, 4, 2),
                        rows=st.slider("Records per learning batch", 30, 150, 60, step=10))
            n_valid = st.slider("Validation records", 100, 400, 200, step=20)
            st.caption("The key is used for this session only and is not stored. The spending cap applies to each run.")
    config = dict(model=model, api_key=key, base_url=base_url, price=preset["price"], cap_usd=cap,
                  logprobs=preset["logprobs"], no_think=preset["no_think"])
    return config, size, n_valid


def load_table():
    source = st.radio("Data", ["Example table (synthetic data with known rules)", "Upload a CSV file"],
                      horizontal=True)
    if source.startswith("Example"):
        table, target = core.example_table()
        return table, target
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return None, None
    return pd.read_csv(upload), None


def learn_tab():
    st.caption("A run on your own table needs a model and an API key. The table is sent to the provider of the model "
               "in the prompts, and this page does not store it. For a free run without a key, replay a saved run on "
               f"the example table below, or open the experimental [Colab notebook]({COLAB_URL}), where an "
               "open-source model runs on a free GPU.")
    config, size, n_valid = model_settings()
    table, default_target = load_table()
    if table is None:
        return
    st.dataframe(table.head(8), use_container_width=True)
    columns = list(table.columns)
    choices = [c for c in columns if 2 <= table[c].nunique(dropna=True) <= 20]
    if not choices:
        st.error("The table has no column with 2 to 20 different values that can serve as the outcome.")
        return
    left, right = st.columns(2)
    target = left.selectbox("Outcome column", choices,
                            index=choices.index(default_target) if default_target in choices else len(choices) - 1)
    values = sorted(table[target].dropna().unique().tolist(), key=str)
    positive = right.selectbox("Value that counts as 1", values, index=len(values) - 1)
    features = st.multiselect("Features", [c for c in columns if c != target],
                              default=core.candidate_features(table, target))
    first, second, _ = st.columns([1.1, 1.9, 1.6])
    start = first.button("Learn Explanations", type="primary", disabled=not features, use_container_width=True)
    replay = False
    if default_target is not None and core.replay_available():
        replay = second.button("Replay a Saved Run (No Key Needed)", use_container_width=True)
        st.caption("The replay runs the framework on the example table with saved answers of Qwen3-8B, at the default "
                   "run size.")
    if start or replay:
        if replay:
            llm, run_size = core.replay_llm(), core.REPLAY_SIZE
            target, positive, n_valid = default_target, 1, core.REPLAY_VALID
            features = core.candidate_features(table, target)
        else:
            if not config["api_key"] or not config["model"]:
                st.error("Enter a model and an API key under \"Model and run size\", or replay a saved run on the "
                         "example table.")
                return
            llm, run_size = core.DemoLLM(**config), size
            problem = llm.check()
            if problem:
                st.error(f"The model could not be reached. {problem}")
                return
        try:
            learn_set, valid = core.prepare(table, target, positive, features, n_valid=n_valid)
        except ValueError as exc:
            st.error(str(exc))
            return
        bar = st.progress(0.0, text="Preparing the templates")
        share = dict(templates=(0.03, "Preparing the templates"), runs=(0.75, "Learning and revising explanations"),
                     programs=(0.95, "Translating the explanations into rule programs"),
                     weights=(0.98, "Estimating the weights of the rules"))

        def progress(stage, done, total):
            begin = dict(templates=0.0, runs=0.03, programs=0.75, weights=0.95)[stage]
            end, text = share[stage]
            bar.progress(begin + (end - begin) * (done / max(total, 1)), text=f"{text} ({done} of {total})")

        try:
            st.session_state["result"] = core.learn(llm, learn_set, valid, progress=progress, **run_size)
        except R.CapExceeded:
            st.error("The saved answers do not cover this run." if replay else
                     "The spending cap was reached before the run finished. Raise the cap under \"Model and run size\".")
            return
        bar.progress(1.0, text="Replayed from the saved answers" if replay else
                     f"Finished in {st.session_state['result']['minutes']:.1f} minutes")
    result = st.session_state.get("result")
    if result:
        show_result(result, "new")
        if not core.PUBLIC:
            st.subheader("Save")
            name = st.text_input("Name of the result", "my_result")
            if st.button("Save This Result"):
                path = core.save(result, name)
                st.success(f"Saved to {path}. The file includes up to 200 validation records for the record view.")


def examples_tab():
    paths = core.saved_results()
    if not paths:
        st.write("No example is available yet.")
        return
    by_name = {p.stem.replace("_", " ").capitalize(): p for p in paths}
    choice = st.radio("Example", list(by_name), horizontal=True, label_visibility="collapsed")
    show_result(core.load(by_name[choice]), "saved")


def footer():
    show(f"<div class='foot'>Paper: <a href='{PAPER_URL}' target='_blank'>{esc(PAPER_TITLE)}</a>, by Pan Li.</div>")
    with st.expander("Cite"):
        st.code(CITATION, language="bibtex")


def main():
    show(STYLE)
    hero()
    first, second = st.tabs(["Examples", "Try Your Own Table"])
    with first:
        examples_tab()
    with second:
        learn_tab()
    footer()


main()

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
st.set_page_config(page_title="RashomonLLM Demo", layout="wide")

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
PAPER_TITLE = ("All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large "
               "Language Models")
PAPER_URL = "https://arxiv.org/abs/2607.09502"
CITATION = """@article{li2026rashomonllm,
  title={All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large Language Models},
  author={Li, Pan},
  journal={arXiv preprint arXiv:2607.09502},
  year={2026}
}"""
BADGES = {"kept": ("#8a8f98", "kept"), "revised": ("#b7791f", "revised"), "new": ("#2f855a", "new"),
          "removed": ("#c53030", "removed")}


def sidebar():
    st.sidebar.header("Model")
    name = st.sidebar.selectbox("Provider", list(PRESETS))
    preset = PRESETS[name]
    model = st.sidebar.text_input("Model", preset["model"])
    base_url = preset["base_url"]
    if base_url is not None:
        base_url = st.sidebar.text_input("Endpoint", base_url)
    env = preset["key_env"]
    hint = f"Uses {env} from the environment when empty" if env else "Leave empty for a local model"
    key = st.sidebar.text_input("API key", type="password", placeholder=hint)
    key = key or (os.environ.get(env, "") if env else "") or ("local" if "localhost" in (base_url or "") else "")
    cap = st.sidebar.number_input("Spending cap per run (US$)", min_value=0.0, value=2.0, step=0.5)
    st.sidebar.header("Run Size")
    size = dict(n_runs=st.sidebar.slider("Runs", 2, 6, 3),
                rounds=st.sidebar.slider("Reflection rounds", 1, 4, 2),
                rows=st.sidebar.slider("Records per learning batch", 30, 150, 60, step=10))
    n_valid = st.sidebar.slider("Validation records", 100, 400, 200, step=20)
    st.sidebar.caption("The key is used for this session only and is not stored. The spending cap applies to "
                       "each run.")
    config = dict(model=model, api_key=key, base_url=base_url, price=preset["price"], cap_usd=cap,
                  logprobs=preset["logprobs"], no_think=preset["no_think"])
    return config, size, n_valid


def badge(status):
    color, label = BADGES[status]
    return (f"<span style='background:{color};color:white;border-radius:4px;padding:1px 6px;font-size:0.75em;"
            f"margin-right:6px'>{label}</span>")


def show_revision(before, after):
    for number, text, status in core.revision(before, after):
        style = "text-decoration:line-through;opacity:0.6" if status == "removed" else ""
        st.markdown(f"<div style='margin:2px 0'>{badge(status)}<span style='{style}'>{number}. "
                    f"{html.escape(text)}</span></div>", unsafe_allow_html=True)


def direction(value):
    return "raises" if value > 0 else ("lowers" if value < 0 else "")


def rule_table(rules, weight):
    return pd.DataFrame([{"Rule": core.short_rule(r["text"]), "Stated direction": direction(r.get("stated", 0)),
                          "Estimated effect": direction(r[weight]), "Weight": round(r[weight], 2),
                          "Run": r["run"] + 1} for r in rules])


def show_result(result, key):
    size = result["size"]
    st.caption(f"Outcome {result['target']} · model {result['model']} · {size['runs']} runs · "
               f"{size['rounds']} reflection rounds · {size['learning_records']:,} learning records")

    st.subheader("Weighted Summary")
    top = core.top_rules(result)
    if top:
        st.write(f"The summary keeps {len(top)} of the {len(result['rules'])} rules that the runs state. The stated "
                 f"direction is what the explanation says about the outcome {result['target']}=1, and the estimated "
                 f"effect is the sign of the weight that the learning records give to the rule.")
        st.dataframe(rule_table(top, "top_weight"), hide_index=True, use_container_width=True)
    else:
        st.write("None of the stated rules separates the records, so the summary is empty.")

    st.subheader("Explanations of the Runs")
    for tab, run in zip(st.tabs([f"Run {r['run_id'] + 1}" for r in result["runs"]]), result["runs"]):
        with tab:
            if run["dropped_features"]:
                st.caption("Features hidden from this run: " + ", ".join(run["dropped_features"]))
            st.markdown(run["explanation"])
            with st.expander("How Reflection Revised the Explanation"):
                current = run["trajectory"][0]["explanation"]
                for step in run["trajectory"][1:]:
                    verdict = "accepted" if step["accepted"] else "not accepted"
                    st.markdown(f"**Round {step['round']}: revision {verdict}**")
                    show_revision(current, step["explanation"])
                    if step["accepted"]:
                        current = step["explanation"]
            with st.expander("Rule Program"):
                st.code(run["program"], language="python")

    records = result["records"]
    if records:
        st.subheader("Rules That Apply to a Record")
        labels = [f"Record {i + 1}" for i in range(len(records))]
        index = labels.index(st.selectbox("Record", labels, key=f"{key}_rec"))
        left, right = st.columns([1, 2])
        left.dataframe(pd.DataFrame({"Feature": list(records[index]), "Value": [str(v) for v in records[index].values()]}),
                       hide_index=True, use_container_width=True)
        applied = core.applicable_rules(result, records[index])
        if applied:
            right.dataframe(rule_table(applied, "weight"), hide_index=True, use_container_width=True)
        else:
            right.write("No rule applies to this record.")

    st.subheader("Download")
    a, b = st.columns(2)
    a.download_button("Rules as text", core.rules_as_text(result), file_name="rashomonllm_rules.txt", key=f"{key}_txt")
    b.download_button("Full result as JSON", json.dumps(result, indent=1, default=str), file_name="rashomonllm_result.json",
                      key=f"{key}_json")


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


def learn_tab(config, size, n_valid):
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
    first, second = st.columns(2)
    start = first.button("Learn Explanations", type="primary", disabled=not features)
    replay = False
    if default_target is not None and core.replay_available():
        replay = second.button("Replay a Saved Run (No Key Needed)")
        second.caption("The replay runs the framework on the example table with saved answers of Qwen3-8B, at the "
                       "default run size.")
    if start or replay:
        if replay:
            llm, run_size = core.replay_llm(), core.REPLAY_SIZE
            target, positive, n_valid = default_target, 1, core.REPLAY_VALID
            features = core.candidate_features(table, target)
        else:
            if not config["api_key"] or not config["model"]:
                st.error("Enter a model and an API key in the sidebar, or replay a saved run on the example table.")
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
            start = dict(templates=0.0, runs=0.03, programs=0.75, weights=0.95)[stage]
            end, text = share[stage]
            bar.progress(start + (end - start) * (done / max(total, 1)), text=f"{text} ({done} of {total})")

        try:
            st.session_state["result"] = core.learn(llm, learn_set, valid, progress=progress, **run_size)
        except R.CapExceeded:
            st.error("The saved answers do not cover this run." if replay else
                     "The spending cap was reached before the run finished. Raise the cap in the sidebar.")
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
    show_result(core.load(by_name[st.selectbox("Example", list(by_name))]), "saved")


def main():
    st.title("RashomonLLM")
    st.write("RashomonLLM learns many natural-language explanations of an outcome, revises each of them against its "
             "own prediction errors, and combines their rules into one weighted summary.")
    st.markdown(f"Paper: [{PAPER_TITLE}]({PAPER_URL}), by Pan Li.")
    with st.expander("Cite"):
        st.code(CITATION, language="bibtex")
    config, size, n_valid = sidebar()
    first, second = st.tabs(["Examples", "Try Your Own Table"])
    with first:
        examples_tab()
    with second:
        st.caption("A run on your own table needs a model and an API key, which you enter in the sidebar. The table is "
                   "sent to the provider of the model in the prompts, and this page does not store it. For a free run "
                   "without a key, replay a saved run on the example table below, or open the "
                   "experimental [Colab notebook](https://colab.research.google.com/github/lpworld/rashomonllm-demo/blob/main/RashomonLLM_demo.ipynb), where an open-source model runs on a free GPU.")
        learn_tab(config, size, n_valid)


main()

# RashomonLLM Demo

RashomonLLM learns many natural-language explanations of an outcome, revises each of them against its own prediction
errors, and combines their rules into one weighted summary. This demo runs the framework on any table with a binary
outcome and shows the explanations that it learns.

**Live demo:** https://rashomonllm.streamlit.app

## Paper

Pan Li. [All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large Language Models](https://arxiv.org/abs/2607.09502). arXiv:2607.09502, 2026.

```bibtex
@article{li2026rashomonllm,
  title={All Explanations are Wrong, But Many Are Useful: Exploring the Rashomon Explanation Set with Large Language Models},
  author={Li, Pan},
  journal={arXiv preprint arXiv:2607.09502},
  year={2026}
}
```

## What the Page Shows

| Section | Content |
|---|---|
| Weighted summary | At most 30 rules across all runs, with the weight of each rule |
| Explanations of the runs | The explanation of each run, and how reflection revised it, where every rule is marked as kept, revised, new, or removed |
| Rule program | The executable program of each explanation |
| Rules that apply to a record | The rules whose conditions a selected record satisfies |

The first tab shows saved examples and needs no model. The second tab runs the framework on the example table or on
a CSV file that you upload.

## Try It Without a Key

| Route | What you get |
|---|---|
| Examples tab | Two saved runs, on Bank Churn and on synthetic data with known rules |
| Replay button in the second tab | A full run on the example table, played back from saved answers of Qwen3-8B |
| Experimental [Colab notebook](https://colab.research.google.com/github/lpworld/rashomonllm-demo/blob/main/RashomonLLM_demo.ipynb) | A run on your own table, where the open-source Qwen3-8B runs on a free GPU inside the notebook |

## Run It on Your Machine

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The page opens at http://localhost:8501.

## Models

A run needs a chat model, which you choose in the sidebar.

| Provider | What you enter |
|---|---|
| OpenAI | A model name and an OpenAI key |
| Qwen3-8B on Tinker | A Tinker key |
| Local model with Ollama | The name of a model that Ollama serves on your machine, with no key |
| Other OpenAI-compatible endpoint | The endpoint, the model name, and a key |

A run with 3 runs and 2 reflection rounds on the example table makes about 115 calls with about 290,000 tokens. The
spending cap in the sidebar applies to each run.

## Data and Keys

The records of the table are sent to the provider of the model in the prompts. The key is used for the session only
and is not stored. On your machine, the page keeps a cache of the model's answers in `cache/`, and it saves a result
in `results/` only when you press the save button.

## Files

| File | Content |
|---|---|
| `app.py` | The page |
| `demo_core.py` | The general interface for a table with a binary outcome, and the check of the rule programs before they are executed |
| `rashomonllm.py`, `data.py` | The method and the example data |
| `examples/` | Saved examples for the first tab |
| `replay/answers.json` | The saved model answers of one run on the example table, for the replay button |
| `RashomonLLM_demo.ipynb` | The experimental Colab notebook |

## Hosting

Set the environment variable `RASHOMON_DEMO_PUBLIC=1` on a public server. The page then saves no result and keeps
the cache in a temporary folder.

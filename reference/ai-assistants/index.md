# AI assistants

An AI assistant can set up the environment for you, run a short test training, write a config for your own files, read a training log, or explain what a model or a metric does. It does this well only if it knows how glacier-ml-fno is set up. Two things give it that knowledge:

- **an instruction file in the repository**, `AGENTS.md` (with a `CLAUDE.md` that imports it), for assistants that work in your terminal and on your files (Claude Code, OpenAI Codex, Cursor, GitHub Copilot and others);
- **this website as plain Markdown**, [`llms.txt`](https://glacier-hic.github.io/glacier-ml-fno/llms.txt) and [`llms-full.txt`](https://glacier-hic.github.io/glacier-ml-fno/llms-full.txt), for any assistant that can read a web page or a file: claude.ai, ChatGPT, Gemini and others.

## Coding agents: start them in the clone

The instruction file is at the top of the repository, so an assistant started in your clone reads it first:

```bash
cd ~/Glacier/glacier-ml-fno            # your clone
conda activate js_fno && source venv/bin/activate
claude                                 # Claude Code; or codex, cursor-agent, ...
```

`AGENTS.md` tells the assistant:

| section                   | what                                                                                                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| which environment this is | `js_fno` and `venv/` on a Linux GPU machine, an MLX env and `venv/` on a Mac, or a conda env of your own; the check that torch sees the GPU and that `neuralop` is this clone's fork |
| first check               | `python -m pytest -q`, then one epoch of the default config on the public test production; the log must say `Using device: cuda:0`                                                   |
| what is here              | the package, the MLX port, the vendored fork, the two workflows, the C++ library, the tools and tests                                                                                |
| data, models, configs     | the channels (e, vx, vy, vz), the readers, `data_source`, the model types and windowing modes, normalization, the grid, the memory of the dense 4D FNO                               |
| rules                     | below                                                                                                                                                                                |

The rules: test small first (one epoch, a crop, a few events), start no long training, sweep or large download without your go, never overwrite or delete a run's `checkpoints/` or `out/` (a test gets its own `model_dir` and `odir`), keep out of GLACIER's files and the environment's `site-packages`, change the vendored fork only on purpose, look keys up instead of guessing, report the command, the device and the metric with its threshold and events, and run the tests after a code change. GLACIER's own instruction files cover the neighbours: its [examples' `AGENTS.md`](https://github.com/glacier-hic/glacier/blob/main/examples/AGENTS.md) for running the productions that write the training files, and [glacier-analysis's](https://github.com/glacier-hic/glacier-analysis/blob/main/AGENTS.md) for analysing them.

Then ask in plain words, for example:

- "Check that this environment trains on the GPU, then run the default config with its own `model_dir` and tell me the loss."
- "Write a config that trains `causal_fno4d_tau_eta` on the `arr_bg` leg of the files in `~/prod/my_production`, with `etau75_3d`, and run one epoch on four events."
- "Compare the `metrics_eval.json` of these two runs: which metric, which threshold, which events?"

| assistant                                                          | file it reads                                                                                               |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Claude Code                                                        | `CLAUDE.md`, which imports `AGENTS.md`                                                                      |
| OpenAI Codex, Cursor, GitHub Copilot, and most other coding agents | `AGENTS.md`                                                                                                 |
| Gemini CLI                                                         | `GEMINI.md` by default: set `AGENTS.md` as its context file in the settings, or tell it to read `AGENTS.md` |
| any other                                                          | tell it: "read `AGENTS.md` first"                                                                           |

`CLAUDE.md` is Claude Code's own file name; other assistants do not look for it. `AGENTS.md` is the name most tools share, which is why the text lives there and `CLAUDE.md` only points to it. Rules of your own (your cluster, where your data are) go into `AGENTS.md` too; keep such changes out of what you commit, or in a branch of your own.

## Chat assistants: give them `llms.txt`

An assistant without access to your files can still answer from the documentation. [`llms.txt`](https://glacier-hic.github.io/glacier-ml-fno/llms.txt) is the index of this site for language models ([llmstxt.org](https://llmstxt.org)): a short description and one line per page, each linking to that page as Markdown.

- **With web access** (claude.ai, ChatGPT, Gemini): put the address in your question. "Using https://glacier-hic.github.io/glacier-ml-fno/llms.txt, which model and windowing should I use for a rollout from the initial condition, and what does `eta_max` need to be on my grid?" The assistant reads the index and then the pages it needs.
- **A single page as Markdown:** add `index.md` to its address, e.g. `https://glacier-hic.github.io/glacier-ml-fno/models/causal/index.md`. This is smaller and cleaner than the HTML page.
- **The whole site in one file:** [`llms-full.txt`](https://glacier-hic.github.io/glacier-ml-fno/llms-full.txt). Use it where the assistant searches an uploaded file (a Claude project, a custom GPT, NotebookLM), or with a model that takes it whole.
- **For commands,** also paste the repository's [`AGENTS.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/AGENTS.md): it is short and holds the environments and the rules.

## What to check yourself

- **Physics claims.** The 3+1D models are work in progress, not validated ([Home](https://glacier-hic.github.io/glacier-ml-fno/index.md)). A number from a test run is a test, not a result.
- **Metrics.** A comparison means something only with the same metric, mask threshold and test events, and with test events the model was not trained on ([Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md)). Ask for all three.
- **Keys and arguments.** Assistants invent plausible config keys and constructor arguments. The truth is the comments of the `config*.yaml`, [Config keys](https://glacier-hic.github.io/glacier-ml-fno/reference/config/index.md) and the source.
- **What actually ran.** Ask for the exact command and the log lines that show the device and the loss. `Using device: cpu` on a GPU machine is the wrong environment.
- **Cost.** A full training takes hours of GPU time and many GB of checkpoints. Decide that yourself; the instruction file tells the assistant to ask first.

## How the `llms` files are made

The plugin `mkdocs-llmstxt` writes the site a second time for language models: `/llms.txt` (one line per page), every page as Markdown next to its HTML (`models/causal/index.md`), and `/llms-full.txt` (all pages in one file), as on [GLACIER's site](https://glacier-hic.github.io/glacier/reference/ai-assistants/).

- **A new page needs a line** in the plugin's `sections` in `mkdocs.yml`, with a short description. The hook `docs/site/_tools/llms_nav_check.py` warns when a page of the nav is missing there, and `mkdocs build --strict` then fails.
- **The conversion** from HTML is prepared in `docs/site/_tools/llms_preprocess.py`: it keeps the labels of content tabs as bold lines and keeps math as TeX.
- **The description at the top** of `llms.txt` is `markdown_description` in `mkdocs.yml`.
- **The instruction file** `AGENTS.md` is not part of the site. Keep it short (it is read at the start of every session) and in step with the pages it summarizes.

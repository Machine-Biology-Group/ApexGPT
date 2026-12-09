# `code/apexgpt/` — training and generation code

Every file in this directory, what it does, and how to run it.
Repository-wide instructions are in [`../../README.md`](../../README.md); a
step-by-step walkthrough from a fresh clone to every reported metric is in
[`../../REPRODUCING.md`](../../REPRODUCING.md).

## Model definition

| File | What it does |
|---|---|
| `model.py` | The ProGen2 model definition used by every script here, built from `ProGenConfig`, `ProGenAttention` with rotary embeddings, `ProGenBlock` and `ProGenModel`. It exposes two heads: `ProGenForTrainerlLM`, which the four `main_*.py` training scripts load, and `ProGenForCausalLM`, which the four `generated_*.py` scripts load. Adapted from the HuggingFace GPT-J implementation, as stated in the file header; the ProGen2 licence is in [`../../licenses/progen2_LICENSE.txt`](../../licenses/progen2_LICENSE.txt). Imported by the other scripts, never run directly. |

## Training

Four scripts: one per task (AMP, MDH) and reward variant (with and without the
exponential-moving-average reward baseline). Each takes a JSON config as its
only argument.

| Script | Task | Reward baseline | Config | Output directory |
|---|---|---|---|---|
| `main_AMP.py` | AMP | none | `config_AMP.json` | `./runs/AMP_GPT_lambda100` |
| `main_AMP_EMA.py` | AMP | EMA | `config_AMP_EMA.json` | `./runs/AMP_GPT_EMA_lambda10` |
| `main_MDH.py` | MDH | none | `config_MDH.json` | `./runs/MDH_GPT_lambda10` |
| `main_MDH_EMA.py` | MDH | EMA | `config_MDH_EMA.json` | `./runs/MDH_GPT_EMA_lambda10` |

```sh
python main_AMP_EMA.py config_AMP_EMA.json
```

All four share one structure: load ProGen2 from `model_name_or_path`, load
ESM2 (`esm.pretrained.esm2_t33_650M_UR50D`) as the latent-space teacher, and
train with a combined loss of the token-level cross-entropy and a
policy-gradient term that rewards closeness to the ESM2 representation of the
training set.

**The EMA pair differs from the non-EMA pair in one line.** In `main_AMP.py`
and `main_MDH.py` the running-average update

```python
record = beta*record + (1-beta)*mse_loss
```

is commented out, so the raw reward is used. In `main_AMP_EMA.py` and
`main_MDH_EMA.py` it is active, so the reward is the raw reward minus an
exponential moving average of its own history, with `beta = 0.9`. The two also
differ in where they save: the non-EMA scripts write one checkpoint per epoch
under a per-epoch path, the EMA scripts write to `output_dir`. The per-epoch
loss trace is written to `output_vector_*.csv` (EMA) or
`output_vector_without_*.csv` (non-EMA) in the working directory.

## Configs

| File | Task | Batch | Epochs | LR | Max seq len | Seed |
|---|---|---|---|---|---|---|
| `config_AMP.json` | AMP | 16 | 50 | 1e-5 | 128 | 42 |
| `config_AMP_EMA.json` | AMP | 16 | 50 | 1e-5 | 128 | 42 |
| `config_MDH.json` | MDH | 4 | 50 | 1e-5 | 512 | *not set* |
| `config_MDH_EMA.json` | MDH | 4 | 50 | 1e-5 | 512 | 42 |

All four read the base checkpoint from `./checkpoints_base/` (created by
[`../../scripts/download_progen2_large.sh`](../../scripts/download_progen2_large.sh))
and the tokenizer from `./checkpoints/tokenizer.json`. The AMP configs train on
`./data/AMP_train.txt`; the MDH configs train on `./data/MDH_train.txt` and
evaluate each epoch on `./data/MDH_test.txt`.

## Generation

| Script | Task | Checkpoint resolution | Outputs |
|---|---|---|---|
| `generated_AMP.py` | AMP | `./output/AMP_GPT_10/best_mode_eval`, falling back to `./output/AMP_GPT_EMA_10/best_mode_eval` | 5 files |
| `generated_AMP_EMA.py` | AMP | `--checkpoint-dir`, defaulting to `./output/AMP_GPT_EMA_10/best_mode_eval` | 3 files |
| `generated_MDH.py` | MDH | `./output/MDH_GPT_10/best_mode_eval`, falling back to `./output/MDH_GPT_EMA_10/best_mode_eval` | 5 files |
| `generated_MDH_EMA.py` | MDH | `--checkpoint-dir`, defaulting to `./output/MDH_GPT_EMA_10/best_mode_eval` | 3 files |

The `_EMA` scripts are the maintained ones. They accept an explicit
`--checkpoint-dir` and `--output-dir`, exit with a message naming the missing
path when no checkpoint is found, and support `--smoke-test` for a small CPU
run. Because `./output/` is not part of this repository, in practice
`--checkpoint-dir` has to be given. Prefer these two scripts.

```sh
python generated_AMP_EMA.py --checkpoint-dir /path/to/ApexGPT_EMA_lambda10_amp \
                            --output-dir ./out
```

Options: `--device` (default `cuda:0`), `--rng-seed` (38), `--max-length` (50),
`--num-samples` (100), `--fp16` (true), `--smoke-test` (false),
`--smoke-draws-primary` (12), `--smoke-draws-combined` (6),
`--smoke-max-contexts` (2).

The `_EMA` scripts write three files, one per decoding strategy. The older
`generated_AMP.py` and `generated_MDH.py` write the same three plus two more
(`test_results_generated_RL_p_t_*_aa_1.csv`) from a second sampling loop that
sweeps sixteen top-p × temperature combinations.

**Sampling values are set inside the scripts, not through `--p` and `--t`.**
Each sampling loop assigns them directly: top-p 0.95 with temperature 0.8 for
AMP and 0.6 for MDH in the three main loops, and top-p
{0.8, 0.85, 0.9, 0.95} × temperature {0.05, 0.1, 0.15, 0.2} in the extra loop
of the older scripts. The sequence sets behind Fig. 1d and Supplementary
Tables 1 and 2 were pooled across a different grid of decoding settings, which
is described in [`../../REPRODUCING.md`](../../REPRODUCING.md) section 2.1;
run the commands given there rather than these defaults if you are
reproducing those tables.

The decoding strategy is set by the context token prepended to the dipeptide
seed, and appears in the output filename:

| Suffix | Context token | Strategy |
|---|---|---|
| `_1_aa` | `1` | N-terminal — generate N→C |
| `_2_aa` | `2` | C-terminal — generate C→N (reverse) |
| `_1_2_aa` | both | Mixture — equal split of the two |

Seeds are dipeptides drawn at random, weighted by their frequency at the
corresponding terminus of the training set.

## Seed distributions

| File | What it holds |
|---|---|
| `AMP_dipeptide_frequency_st.pkl` | Pickled dict with `Forward` and `Reverse` keys, each mapping a terminal dipeptide to its frequency in the AMP training set. Read by `generated_AMP*.py`. Byte-identical to the copy in [`../../data/frequency_seeds/`](../../data/frequency_seeds/). |
| `MDH_top10_frequency_st.pkl` | The same for MDH, read by `generated_MDH*.py`. |

## Directories

| Directory | Contents |
|---|---|
| `checkpoints/` | `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json` — the ProGen2 tokenizer. The scripts load `tokenizer.json` from here. |
| `data/` | `AMP_train.txt`, `MDH_train.txt` and `MDH_test.txt`, the files the configs point at. Byte-identical to [`../../data/training/`](../../data/training/); this copy exists so the configs resolve relative to this directory. |
| `checkpoints_base/` | Not in the repository. Created by `download_progen2_large.sh`; holds the public ProGen2-large base model. |
| `runs/`, `output/` | Not in the repository. Created by training; hold checkpoints and loss traces. |

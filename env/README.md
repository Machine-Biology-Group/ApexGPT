# `env/` — software environment

| File | What it does |
|---|---|
| `environment.yml` | Pinned Conda environment exported from the machine used for the manuscript. Creates an environment named `Bert` with the PyTorch, Transformers, `fair-esm` and tokenizer versions the training and generation scripts were run against. |

```sh
conda env create -f env/environment.yml
conda activate Bert
```

The pinned versions matter: `code/apexgpt/model.py` is adapted from a specific
HuggingFace GPT-J implementation, and the training scripts use the
`transformers` scheduler and `Trainer` argument names from that release.

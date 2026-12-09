# `data/` — training data, generated sequences and predictor outputs

Nothing here is produced at run time. These are the sequences the models were
trained on, and generated-sequence and predictor-output files retained from the
source project.

If you are reproducing the numbers in Fig. 1d or Supplementary Tables 1 and 2,
work from the Zenodo archival snapshot rather than from this directory:
[`../REPRODUCING.md`](../REPRODUCING.md) starts from `SNAPSHOT/MANIFEST.tsv`,
which maps every deposited file to the table and row it feeds, with checksums.

## Reading a filename

Result filenames encode the model, the decoding strategy and the guidance
setting.

| Fragment | Meaning |
|---|---|
| `test_results_…` | ApexGPT — the latent-space-guided model |
| `base_results_…` | BaseGPT — the unguided ablation |
| `…_1_aa` | N-terminal decoding, generated N→C |
| `…_2_aa` | C-terminal decoding, generated C→N |
| `…_1_2_aa` | Mixture, equal split of the two |
| `…_10` | λ = 10, trained with the EMA reward baseline |
| `…_without_100` | λ = 100, trained without the EMA reward baseline |
| `…_MIC_prediction.csv` | APEX predicted MIC, one column per bacterial strain, one row per sequence |
| `…_prediction.csv`, `macrel_*.csv` | Macrel output: `Access`, `Sequence`, `AMP_family`, `is_AMP`, `AMP_probability`, `Hemolytic`, `Hemolytic_probability` |
| `.fasta` | the same sequences in FASTA |

One exception to the prefix rule: files under `results/mdh/ApexGPT_*/` are
named `base_results_…` even though they are ApexGPT output. For the MDH task
the directory name, not the filename prefix, identifies the model.

## `training/`

| File | Contents |
|---|---|
| `AMP_train.txt` | The antimicrobial peptide training set, 42,210 sequences, one per line, no header. |
| `MDH_train.txt` | The malate dehydrogenase training set, one sequence per line. |
| `MDH_test.txt` | The held-out MDH split, evaluated at each epoch by the MDH configs. |

Byte-identical copies sit in `code/apexgpt/data/`, where the training configs
expect to find them.

## `frequency_seeds/`

| File | Contents |
|---|---|
| `AMP_dipeptide_frequency_st.pkl` | Pickled dict with `Forward` and `Reverse` keys mapping each terminal dipeptide to its frequency in the AMP training set. Generation draws its seed dipeptides from these weights. |
| `MDH_top10_frequency_st.pkl` | The same for MDH. |

Byte-identical to the copies the generation scripts read from
`code/apexgpt/`; duplicated here so the seeding distribution can be inspected
without the code.

## `results/amp/`

Three directories, one per model: `ApexGPT_EMA_lambda10` (λ = 10 with the EMA
reward baseline), `ApexGPT_lambda100` (λ = 100 without it) and `BaseGPT` (the
unguided ablation). Each holds four files for each of the three decoding
strategies — the generated sequences as `.csv` with a single `Sequence`
column, the same sequences as `.fasta`, the APEX MIC predictions, and the
Macrel predictions. Twelve files per directory, 10,000 sequences per file.

## `results/mdh/`

Three directories — `ApexGPT_EMA_lambda10`, `ApexGPT_lambda10` and `BaseGPT` —
each holding one generated-sequence file per decoding strategy, 4,000
sequences per file. MDH function-predictor output is not included here; the
MDH evaluation is described in [`../REPRODUCING.md`](../REPRODUCING.md)
sections 2.4 and 2.7.

## `results/baselines/`

Published generators compared against in Fig. 1d, each as generated sequences
plus predictor output:

| Prefix | Model |
|---|---|
| `amp_gan_generation*` | AMP-GAN |
| `diff_amp*` | Diff-AMP |
| `unconstrained_10000_Basic*` | VAE-Basic |
| `unconstrained_10000_HydrAMP*` | HydrAMP |
| `unconstrained_10000_PepCVAE*` | PepCVAE |

`macrel_ampgan.csv`, `macrel_diffamp.csv`, `macrel_basic.csv`,
`macrel_hydr.csv` and `macrel_pepcvae.csv` hold the Macrel output for those
five. `macrel_progen2_train.csv` and `macrel_progen2_test.csv` hold Macrel
output for two ProGen2 generation sets of 10,000 sequences each.

## `results/figures/`

`AMP_methods_comparation.pdf`, `MDH_methods_comparation.pdf` and
`Training_step.pdf` — figure drafts retained from the source project. The
figures in the manuscript were produced separately; these are kept for
provenance and are not inputs to anything.

## `demo/smoke_generation/`

Expected output of the `--smoke-test` run, under `amp_cpu` and `mdh_cpu`: a
handful of sequences per decoding strategy, enough to confirm that a fresh
install generates at all on CPU. Compare against these after running the smoke
test as described in [`../README.md`](../README.md).

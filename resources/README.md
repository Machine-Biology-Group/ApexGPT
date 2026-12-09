# `resources/` — tokenizer

| Path | What it holds |
|---|---|
| `progen2_tokenizer/tokenizer.json` | The ProGen2 BPE tokenizer vocabulary and merge rules. |
| `progen2_tokenizer/tokenizer_config.json` | Tokenizer class and special-token configuration. |
| `progen2_tokenizer/special_tokens_map.json` | Mapping for the pad, start and end tokens. |

This is a reference copy of the tokenizer in HuggingFace layout. The training
and generation scripts load the tokenizer from
`code/apexgpt/checkpoints/tokenizer.json`, not from here. The two are the same
vocabulary; this copy exists so the tokenizer can be loaded with
`AutoTokenizer.from_pretrained('resources/progen2_tokenizer')` without the rest
of the code.

# Hermes Agent Reasoning Trace Formatter

Converts `lambda/hermes-agent-reasoning-traces` ShareGPT rows into lightweight Hugging Face `messages` JSONL for multi-turn reasoning SFT.

The converter emits target-specific ChatML dialects:

- `qwen3_5`: Qwen3.5 ChatML, including Qwen3-style `<think>` and Qwen tool-call blocks.
- `gemma4`: Gemma4 ChatML-style role/content rows whose contents are Gemma4-native control text.

Every source dataset row stays one output row per target model. The converter only changes the chat/tool/reasoning format.

## Usage

```bash
pip install -e .
dataset-formatter convert \
  --output-dir out \
  --configs kimi glm-5.1 \
  --targets qwen3_5 gemma4 \
  --split train \
  --limit 10

dataset-formatter validate --output-dir out --tokenize-check
```

This default `conversation` sample mode preserves row counts:

```text
output rows = source rows * number of targets
```

For example, `--limit 10 --configs kimi glm-5.1 --targets qwen3_5 gemma4` writes `10 * 2 * 2 = 40` output records.

Outputs:

- `out/qwen3_5/train.jsonl`
- `out/gemma4/train.jsonl`
- `out/diagnostics/report.json`
- `out/diagnostics/rejects.jsonl`

Each row is Hugging Face `json` loadable and contains only `messages`:

```python
from datasets import load_dataset

ds = load_dataset("json", data_files="out/qwen3_5/train.jsonl", split="train")
print(ds[0])
# {"messages": [{"role": "system", "content": "..."}, ...]}
```

The `messages` content is already target-formatted:

- Qwen3.5 messages contain ChatML-compatible role/content text, including tool instructions in the system message, `<think>`, `<tool_call>`, and `<tool_response>`.
- Gemma4 messages contain Gemma4-native content inside role/content rows, including `<|think|>`, `<|tool>`, `<|channel>thought`, `<|tool_call>`, and `<|tool_response>`.

Do not train directly on a plain joined text field. Create `input_ids` and assistant-only `labels` on the training node.

## Training-time preprocessing

Tokenization and masking happen in the training script, so only the compact `messages` JSONL needs to move between machines.

```python
from datasets import load_dataset
from transformers import AutoTokenizer
from dataset_formatter.preprocess import make_preprocess_fn

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
dataset = load_dataset("json", data_files="out/qwen3_5/train.jsonl", split="train")

dataset = dataset.map(
    make_preprocess_fn("qwen3_5", tokenizer, max_length=32768),
    remove_columns=["messages"],
)
```

For Gemma4:

```python
from datasets import load_dataset
from transformers import AutoProcessor
from dataset_formatter.preprocess import make_preprocess_fn

tokenizer = AutoProcessor.from_pretrained("google/gemma-4-E4B-it")
dataset = load_dataset("json", data_files="out/gemma4/train.jsonl", split="train")

dataset = dataset.map(
    make_preprocess_fn("gemma4", tokenizer, max_length=32768),
    remove_columns=["messages"],
)
```

After mapping, each item contains:

- `input_ids`
- `attention_mask`
- `labels` with non-assistant tokens set to `-100`
- `assistant_masks` as `0/1` masks for TRL-style collators

```python
print(dataset[0].keys())
```

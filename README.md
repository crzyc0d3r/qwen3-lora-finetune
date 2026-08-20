# qwen3-lora-finetune

Fine-tune [Qwen3](https://github.com/QwenLM/Qwen3) locally with
[Unsloth](https://github.com/unslothai/unsloth) using LoRA adapters, then run
the result in Qwen3's *thinking* and *non-thinking* inference modes.

## What it does and why

Full fine-tuning of a 14B-parameter model is out of reach for a single GPU.
This project instead:

1. loads the base model in 4-bit,
2. attaches small trainable LoRA adapters (the base weights stay frozen),
3. trains on a **mix of reasoning and conversational data** — math problems
   with chain-of-thought solutions, blended with generic instruction data so
   the model gains reasoning skill without losing chat ability,
4. saves just the adapters and runs inference with an explicit
   `enable_thinking` switch.

The dataset preparation follows a few deliberate rules: every example becomes
a consistent prompt/response pair, chain-of-thought steps are kept in the
completion, and the final answer is clearly marked.

## Code map

| File | Responsibility |
| --- | --- |
| `config.py` | Every knob in one place: model name, LoRA rank/alpha/target modules, dataset ids, mixing ratio, trainer hyperparameters. |
| `data_prep.py` | Loads the reasoning and non-reasoning datasets, converts both to one chat format, renders them with the tokenizer's chat template, and mixes them at `CHAT_PERCENTAGE`. |
| `finetune.py` | The pipeline driver: load model → attach LoRA → build dataset → `SFTTrainer` → save `lora_model/`. |
| `inference.py` | CLI that loads the tuned model and generates with `enable_thinking` on or off. |

```mermaid
flowchart LR
    subgraph data
        R[Reasoning dataset<br/>math + chain of thought] --> P[data_prep.py<br/>standardize + mix]
        C[Chat dataset<br/>instructions] --> P
    end
    M[Qwen3 base model<br/>4-bit] --> L[LoRA adapters]
    P --> T[SFTTrainer<br/>finetune.py]
    L --> T
    T --> S[lora_model/]
    S --> I[inference.py<br/>thinking / non-thinking]
```

## Run it

```bash
pip install -r requirements.txt

# Train (single GPU, ~16 GB VRAM for the 14B model in 4-bit;
# switch config.MODEL_NAME to unsloth/Qwen3-4B for smaller cards)
python finetune.py

# Inference — direct answer
python inference.py --prompt "Solve x^2 + 5x + 6 = 0"

# Inference — with the explicit reasoning trace
python inference.py --prompt "Solve x^2 + 5x + 6 = 0" --thinking
```

No API keys are required; everything runs locally.

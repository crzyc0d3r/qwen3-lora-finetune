"""Load and standardize the reasoning and non-reasoning datasets.

Both sources are converted to one conversational format so each training
example is a clean, consistent prompt/response pair:

* Reasoning data: math problems paired with chain-of-thought solutions.
  The problem becomes the user turn and the worked solution (with the
  final answer clearly marked) becomes the assistant turn.
* Non-reasoning data: generic instruction-following conversations,
  standardized with the tokenizer's chat template.
"""

from datasets import load_dataset
from unsloth.chat_templates import standardize_sharegpt

import config


def load_reasoning_conversations():
    """Math problems + chain-of-thought solutions -> chat conversations."""
    dataset = load_dataset(config.REASONING_DATASET, split="cot")

    def to_conversation(examples):
        problems = examples["problem"]
        solutions = examples["generated_solution"]
        conversations = []
        for problem, solution in zip(problems, solutions):
            conversations.append([
                {"role": "user", "content": problem},
                {"role": "assistant", "content": solution},
            ])
        return {"conversations": conversations}

    return dataset.map(to_conversation, batched=True)


def load_chat_conversations():
    """Generic instruction data, standardized to the same chat format."""
    dataset = load_dataset(config.NON_REASONING_DATASET, split="train")
    return standardize_sharegpt(dataset)


def build_mixed_dataset(tokenizer):
    """Render both sources with the chat template and mix them.

    The chat share is controlled by ``config.CHAT_PERCENTAGE`` so the
    model keeps general conversational ability while it learns to reason.
    Returns a list of rendered training texts.
    """
    import pandas as pd

    reasoning = load_reasoning_conversations()
    chat = load_chat_conversations()

    reasoning_texts = tokenizer.apply_chat_template(
        reasoning["conversations"], tokenize=False,
    )
    chat_texts = tokenizer.apply_chat_template(
        chat["conversations"], tokenize=False,
    )

    n_chat = int(len(reasoning_texts) * config.CHAT_PERCENTAGE
                 / (1.0 - config.CHAT_PERCENTAGE))
    chat_series = pd.Series(chat_texts).sample(
        n=min(n_chat, len(chat_texts)), random_state=2407,
    )
    data = pd.concat([pd.Series(reasoning_texts), chat_series])
    return data.sample(frac=1.0, random_state=3407).reset_index(drop=True).tolist()

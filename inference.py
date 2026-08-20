"""Run the fine-tuned model in thinking and non-thinking modes.

Qwen3 supports an ``enable_thinking`` switch in its chat template: when
enabled the model emits an explicit reasoning trace inside <think> tags
before the final answer; when disabled it answers directly.
"""

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer


def generate(model_dir: str, prompt: str, thinking: bool) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto")

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.6 if thinking else 0.7,
        top_p=0.95 if thinking else 0.8,
    )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="lora_model")
    parser.add_argument("--prompt", default="Solve x^2 + 5x + 6 = 0")
    parser.add_argument("--thinking", action="store_true",
                        help="Enable the explicit reasoning trace")
    args = parser.parse_args()
    print(generate(args.model_dir, args.prompt, args.thinking))


if __name__ == "__main__":
    main()

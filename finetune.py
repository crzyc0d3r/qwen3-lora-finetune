"""LoRA fine-tuning of Qwen3 with Unsloth.

Pipeline: load the 4-bit base model -> attach LoRA adapters -> build the
mixed reasoning/chat dataset -> train with TRL's SFTTrainer -> save the
adapters.  Runs fully locally on a single GPU (~16 GB VRAM for the 14B
model in 4-bit).
"""

from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

import config
import data_prep


def load_model():
    """Step 1: load the base model and tokenizer in 4-bit."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.MODEL_NAME,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=config.LOAD_IN_4BIT,
    )
    return model, tokenizer


def attach_lora(model):
    """Step 2: wrap the frozen base model with trainable LoRA adapters."""
    return FastLanguageModel.get_peft_model(
        model,
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.TARGET_MODULES,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )


def build_trainer(model, tokenizer, texts):
    """Step 3: configure TRL's SFTTrainer with the mixed dataset."""
    dataset = Dataset.from_dict({"text": texts})
    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config.MAX_SEQ_LENGTH,
        args=SFTConfig(
            per_device_train_batch_size=config.BATCH_SIZE,
            gradient_accumulation_steps=config.GRAD_ACCUM_STEPS,
            warmup_steps=config.WARMUP_STEPS,
            max_steps=config.MAX_STEPS,
            learning_rate=config.LEARNING_RATE,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=config.OUTPUT_DIR,
            report_to="none",
        ),
    )


def main():
    model, tokenizer = load_model()
    model = attach_lora(model)
    texts = data_prep.build_mixed_dataset(tokenizer)
    trainer = build_trainer(model, tokenizer, texts)
    stats = trainer.train()
    print(stats)
    model.save_pretrained("lora_model")
    tokenizer.save_pretrained("lora_model")


if __name__ == "__main__":
    main()

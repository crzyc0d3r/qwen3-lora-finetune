"""Central configuration for the fine-tuning pipeline."""

MODEL_NAME = "unsloth/Qwen3-14B"
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True

# LoRA
LORA_RANK = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Datasets
REASONING_DATASET = "unsloth/OpenMathReasoning-mini"
NON_REASONING_DATASET = "mlabonne/FineTome-100k"
# Fraction of chat (non-reasoning) samples to mix in alongside reasoning data.
CHAT_PERCENTAGE = 0.25

# Training
LEARNING_RATE = 2e-4
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 4
WARMUP_STEPS = 5
MAX_STEPS = 60
OUTPUT_DIR = "outputs"

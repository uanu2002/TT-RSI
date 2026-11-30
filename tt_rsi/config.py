from dataclasses import dataclass

SEED = 42
BATCH_SIZE = 32
MAX_CONTEXT = 40_960


@dataclass(frozen=True)
class SamplingConfig:
    reference_temperature: float = 1.0
    reference_top_p: float = 0.95
    max_generation: int = 38_912
    max_context: int = MAX_CONTEXT
    student_temperature: float = 1.1
    student_top_p: float = 0.95
    student_top_k: int = 20
    student_max_tokens: int = 1024
    answer_recovery_tokens: int = 64


@dataclass(frozen=True)
class TrainingConfig:
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )
    learning_rate: float = 5e-6
    weight_decay: float = 0.0
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    schedule_steps: int = 27_600
    updates: int = 100
    save_steps: int = 25
    max_grad_norm: float = 0.1
    kl_temperature: float = 1.1
    kl_clip: float = 0.05
    alpha: float = 0.5
    tau: float = 1e-4
    loss_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pipeline: bool = False
    seed: int = SEED


@dataclass(frozen=True)
class EngineConfig:
    tensor_parallel_size: int = 4
    max_num_seqs: int = 64
    gpu_memory_utilization: float = 0.6
    seed: int = SEED

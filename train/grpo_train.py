"""Short GRPO run (TRL + LoRA) on the Hindi number-word task.

Trains a small instruct model with verifiable rewards: +1 when the number inside
<answer></answer> is exactly right, plus a small bonus for using the answer format.
Training prompts are generated from item seeds that never overlap evaluation's
(eval defaults to seed 2026; see check_seed_separation).

Example (Kaggle T4, roughly 1-2 hours for 200 steps with the defaults). Run on a
single GPU: with two visible GPUs the trainer falls back to DataParallel, which
GRPO's generation step doesn't support.
    CUDA_VISIBLE_DEVICES=0 python train/grpo_train.py --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 200 --out runs/grpo-0.5b

Then evaluate the trained adapter with exactly the same grid as the baseline:
    python eval/run_eval.py --models Qwen/Qwen2.5-0.5B-Instruct \
        --adapter runs/grpo-0.5b/adapter --n-per-cell 50 --out results/after_grpo

Written against TRL 1.19 (GRPOConfig no longer has max_prompt_length).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import reasoning_gym  # noqa: E402
from reasoning_gym.utils import extract_answer  # noqa: E402

import hindi_number_gym  # noqa: E402,F401  (registers the task)
from hindi_number_gym import DATASET_NAME, parse_integer_answer  # noqa: E402

EVAL_SEED = 2026  # eval/run_eval.py's default --seed
# Reasoning Gym seeds item i with Random(seed + i), so train and eval only differ if
# their *ranges* of item seeds are disjoint, not merely their base seeds. Reserve
# enough eval item seeds for --n-per-cell up to 10,000.
EVAL_ITEM_SEEDS = range(EVAL_SEED, EVAL_SEED + 10_000)
DEFAULT_TRAIN_SEED = 100_000


def check_seed_separation(seed: int, n_train: int) -> None:
    train_seeds = range(seed, seed + n_train)
    if train_seeds.start < EVAL_ITEM_SEEDS.stop and EVAL_ITEM_SEEDS.start < train_seeds.stop:
        raise SystemExit(
            f"Training items would use seeds {train_seeds.start}-{train_seeds.stop - 1}, overlapping the eval "
            f"items' seeds {EVAL_ITEM_SEEDS.start}-{EVAL_ITEM_SEEDS.stop - 1}, so the model would train on eval "
            f"problems. Use e.g. --seed {DEFAULT_TRAIN_SEED}."
        )


SYSTEM_PROMPT = (
    "You are a careful assistant. Work the problem out step by step, then give only the "
    "final number, written in digits, inside <answer></answer> tags."
)


def _text(completion) -> str:
    """TRL passes plain strings for text prompts and message lists for chat prompts."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return completion[-1].get("content", "")
    return str(completion)


def correctness_reward(completions, solution, **kwargs) -> list[float]:
    rewards = []
    for comp, sol in zip(completions, solution):
        value = parse_integer_answer(extract_answer(_text(comp)))
        rewards.append(1.0 if value is not None and value == int(sol) else 0.0)
    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    """1.0 if there is exactly one <answer> block and it holds a plain integer."""
    rewards = []
    for comp in completions:
        text = _text(comp)
        one_block = text.count("<answer>") == 1 and text.count("</answer>") == 1
        rewards.append(1.0 if one_block and parse_integer_answer(extract_answer(text)) is not None else 0.0)
    return rewards


def build_dataset(n: int, seed: int, max_value: int, min_terms: int, max_terms: int, instruction_language: str):
    from datasets import Dataset

    rg = reasoning_gym.create_dataset(
        DATASET_NAME,
        seed=seed,
        size=n,
        max_value=max_value,
        min_terms=min_terms,
        max_terms=max_terms,
        instruction_language=instruction_language,
    )
    rows = []
    for item in rg:
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["question"]},
                ],
                "solution": item["metadata"]["solution"],
                "task_type": item["metadata"]["task_type"],
            }
        )
    return Dataset.from_list(rows)


def save_reward_curve(log_history: list[dict], out_dir: str) -> None:
    import csv

    keys = sorted({k for row in log_history for k in row})
    with open(os.path.join(out_dir, "log_history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log_history)

    steps, correct = [], []
    for row in log_history:
        for k in row:
            if "correctness_reward" in k and k.endswith("mean"):
                steps.append(row.get("step"))
                correct.append(row[k])
                break
    if not steps:
        print("No per-function reward found in the logs; skipping plot.")
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(steps, correct, linewidth=1.5)
    ax.set_xlabel("training step")
    ax.set_ylabel("mean correctness reward")
    ax.set_ylim(0, 1)
    ax.set_title("GRPO on Hindi number words")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reward_curve.png"), dpi=150)
    print(f"Saved {os.path.join(out_dir, 'reward_curve.png')}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="runs/grpo")
    p.add_argument(
        "--seed", type=int, default=DEFAULT_TRAIN_SEED, help="Training-data seed (item seeds must not overlap eval's)"
    )
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--max-value", type=int, default=99_999)
    p.add_argument("--min-terms", type=int, default=1)
    p.add_argument("--max-terms", type=int, default=3)
    p.add_argument("--instruction-language", choices=["hi", "en"], default="hi")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16, help="Completions per device step (multiple of --num-generations)")
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--format-weight", type=float, default=0.2)
    args = p.parse_args(argv)

    check_seed_separation(args.seed, args.n_train)
    if args.batch_size % args.num_generations:
        raise SystemExit("--batch-size must be a multiple of --num-generations")

    # Must happen before torch initialises CUDA. Launching with accelerate/torchrun sets
    # LOCAL_RANK and handles devices itself, so leave that case alone.
    if "LOCAL_RANK" not in os.environ:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    os.makedirs(args.out, exist_ok=True)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # T4/P100 have no bf16: keep weights in fp32 and let fp16 autocast handle speed,
    # so LoRA parameters (and their gradients) stay fp32.
    model_dtype = torch.bfloat16 if bf16 else torch.float32

    train_ds = build_dataset(
        args.n_train, args.seed, args.max_value, args.min_terms, args.max_terms, args.instruction_language
    )

    config = GRPOConfig(
        output_dir=os.path.join(args.out, "trainer"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=1.0,
        max_steps=args.max_steps,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        reward_weights=[1.0, args.format_weight],
        seed=args.seed,
        model_init_kwargs={"dtype": model_dtype},  # TRL 1.x / recent transformers use "dtype"
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[correctness_reward, format_reward],
        args=config,
        train_dataset=train_ds,
        peft_config=peft_config,
    )
    trainer.train()

    adapter_dir = os.path.join(args.out, "adapter")
    trainer.model.save_pretrained(adapter_dir)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    save_reward_curve(trainer.state.log_history, args.out)
    print(f"Saved LoRA adapter to {adapter_dir}")


if __name__ == "__main__":
    main()

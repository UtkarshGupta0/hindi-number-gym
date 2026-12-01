"""Baseline evaluation on the Hindi number-word task.

Runs one or more Hugging Face chat models over a grid of
    magnitude (up to 99 / up to 99,999 / up to 99 crore)
  x task      (convert words->digits / 2 terms / 3-4 terms)
  x format    (numbers as Hindi words, and - for arithmetic - the same problems
               with numbers as digits, the control condition)
and writes per-item results plus a summary table with 95% confidence intervals.

Example (Kaggle T4):
    python eval/run_eval.py \
        --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
        --n-per-cell 50 --out results/baseline

Pipeline smoke test without a GPU or model download:
    python eval/run_eval.py --backend oracle --models oracle --n-per-cell 20 --out results/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import reasoning_gym  # noqa: E402
from reasoning_gym.utils import extract_answer  # noqa: E402

import hindi_number_gym  # noqa: E402,F401  (registers the task)
from hindi_number_gym import DATASET_NAME, parse_integer_answer  # noqa: E402

SYSTEM_PROMPT = (
    "You are a careful assistant. Work the problem out step by step, then give only the "
    "final number, written in digits, inside <answer></answer> tags."
)

MAGNITUDES = [("up to 99", 99), ("up to 99,999", 99_999), ("up to 99 crore", 99_99_99_999)]
TASKS = [("convert", 1, 1), ("2 terms", 2, 2), ("3-4 terms", 3, 4)]

_LAST_NUMBER = re.compile(r"[+-]?[0-9०-९][0-9०-९,  ]*[0-9०-९]|[+-]?[0-9०-९]")


@dataclass
class Cell:
    magnitude: str
    max_value: int
    task: str
    min_terms: int
    max_terms: int
    number_format: str


def build_cells(include_digits_control: bool) -> list[Cell]:
    cells = []
    for mag, max_value in MAGNITUDES:
        for task, lo, hi in TASKS:
            cells.append(Cell(mag, max_value, task, lo, hi, "words"))
            if include_digits_control and lo >= 2:
                cells.append(Cell(mag, max_value, task, lo, hi, "digits"))
    return cells


def lenient_extract(completion: str) -> str | None:
    """Fallback when the model forgot the tags: take the last number in the text."""
    matches = _LAST_NUMBER.findall(completion)
    return matches[-1] if matches else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# --- generation backends --------------------------------------------------------


class OracleGenerator:
    """Answers correctly 70% of the time; used only to smoke-test the pipeline."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.truncated_last: list[bool] = []

    def generate(self, items: list[dict], max_new_tokens: int) -> list[str]:
        out = []
        for it in items:
            sol = it["metadata"]["solution"]
            r = self.rng.random()
            if r < 0.6:
                out.append(f"Let me add it up.\n<answer>{sol}</answer>")
            elif r < 0.7:
                out.append(f"The answer is {sol:,}.")  # no tags: only lenient scoring catches it
            else:
                out.append(f"<answer>{sol + 1}</answer>")
        self.truncated_last = [False] * len(items)
        return out


class HFGenerator:
    def __init__(self, model_name: str, adapter: str | None, dtype: str, batch_size: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype, device_map="auto")
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self.batch_size = batch_size
        self.truncated_last: list[bool] = []

    def _prompt(self, question: str) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, items: list[dict], max_new_tokens: int) -> list[str]:
        torch = self.torch
        outputs, truncated = [], []
        for i in range(0, len(items), self.batch_size):
            batch = items[i : i + self.batch_size]
            prompts = [self._prompt(it["question"]) for it in batch]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tok.pad_token_id,
                )
            new_tokens = gen[:, enc["input_ids"].shape[1] :]
            for row in new_tokens:
                text = self.tok.decode(row, skip_special_tokens=True)
                outputs.append(text)
                n_real = int((row != self.tok.pad_token_id).sum())
                truncated.append(n_real >= max_new_tokens)
        self.truncated_last = truncated
        return outputs


# --- main -------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    os.makedirs(args.out, exist_ok=True)
    cells = build_cells(include_digits_control=not args.no_digits_control)
    languages = ["hi", "en"] if args.instruction_language == "both" else [args.instruction_language]

    summary_rows = []
    for model_name in args.models:
        label = model_name if not args.adapter else f"{model_name} + {os.path.basename(args.adapter.rstrip('/'))}"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        if args.backend == "oracle":
            gen = OracleGenerator(seed=args.seed)
        else:
            gen = HFGenerator(model_name, args.adapter, args.dtype, args.batch_size)

        items_path = os.path.join(args.out, f"{slug}.items.jsonl")
        with open(items_path, "w", encoding="utf-8") as f_items:
            for lang in languages:
                for c in cells:
                    ds = reasoning_gym.create_dataset(
                        DATASET_NAME,
                        seed=args.seed,  # same seed in every cell => words/digits cells are paired
                        size=args.n_per_cell,
                        max_value=c.max_value,
                        min_terms=c.min_terms,
                        max_terms=c.max_terms,
                        number_format=c.number_format,
                        instruction_language=lang,
                    )
                    items = list(ds)
                    t0 = time.time()
                    completions = gen.generate(items, args.max_new_tokens)
                    k_strict = k_lenient = n_trunc = n_no_tag = 0
                    for it, comp, trunc in zip(items, completions, gen.truncated_last):
                        tagged = extract_answer(comp)
                        strict = ds.score_answer(tagged, it) if tagged is not None else 0.0
                        loose_ans = tagged if tagged is not None else lenient_extract(comp)
                        lenient = ds.score_answer(loose_ans, it)
                        k_strict += int(strict == 1.0)
                        k_lenient += int(lenient == 1.0)
                        n_trunc += int(trunc)
                        n_no_tag += int(tagged is None)
                        f_items.write(
                            json.dumps(
                                {
                                    "model": label,
                                    "instruction_language": lang,
                                    "magnitude": c.magnitude,
                                    "task": c.task,
                                    "number_format": c.number_format,
                                    "question": it["question"],
                                    "solution": it["metadata"]["solution"],
                                    "completion": comp,
                                    "extracted": tagged,
                                    "parsed": parse_integer_answer(loose_ans),
                                    "correct_strict": strict == 1.0,
                                    "correct_lenient": lenient == 1.0,
                                    "truncated": trunc,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    n = len(items)
                    lo, hi = wilson(k_strict, n)
                    row = {
                        "model": label,
                        "instruction_language": lang,
                        "magnitude": c.magnitude,
                        "task": c.task,
                        "number_format": c.number_format,
                        "n": n,
                        "acc_strict": k_strict / n,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "acc_lenient": k_lenient / n,
                        "no_answer_tag": n_no_tag / n,
                        "truncated": n_trunc / n,
                        "seconds": round(time.time() - t0, 1),
                    }
                    summary_rows.append(row)
                    print(
                        f"[{label} | {lang}] {c.magnitude:>15} | {c.task:<9} | {c.number_format:<6} "
                        f"strict {row['acc_strict']:.0%} [{lo:.0%}-{hi:.0%}]  lenient {row['acc_lenient']:.0%}  "
                        f"no-tag {row['no_answer_tag']:.0%}  ({row['seconds']}s)",
                        flush=True,
                    )
        del gen

    write_summaries(summary_rows, args.out)


def write_summaries(rows: list[dict], out_dir: str) -> None:
    import csv

    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Results", ""]
    lines.append(
        "Strict accuracy (answer inside `<answer>` tags), 95% Wilson interval in brackets. "
        "**Words** = numbers written as Hindi words; **Digits** = the identical problems with "
        "numbers as digits. **Gap** = Digits minus Words, i.e. the accuracy lost to reading "
        "Hindi number words."
    )
    lines.append("")
    by_key: dict[tuple, dict] = {}
    for r in rows:
        by_key[(r["model"], r["instruction_language"], r["magnitude"], r["task"], r["number_format"])] = r

    def fmt(r):
        return f"{r['acc_strict']:.0%} [{r['ci95_low']:.0%}-{r['ci95_high']:.0%}]"

    for model in dict.fromkeys(r["model"] for r in rows):
        for lang in dict.fromkeys(r["instruction_language"] for r in rows if r["model"] == model):
            lines.append(f"## {model} (instructions: {'Hindi' if lang == 'hi' else 'English'})")
            lines.append("")
            lines.append("| Numbers | Task | Words | Digits | Gap | Lenient (words) | No tag (words) |")
            lines.append("|---|---|---|---|---|---|---|")
            for mag, _ in MAGNITUDES:
                for task, _, _ in TASKS:
                    w_ = by_key.get((model, lang, mag, task, "words"))
                    d_ = by_key.get((model, lang, mag, task, "digits"))
                    if not w_:
                        continue
                    gap = f"{(d_['acc_strict'] - w_['acc_strict']) * 100:+.0f} pts" if d_ else "n/a"
                    lines.append(
                        f"| {mag} | {task} | {fmt(w_)} | {fmt(d_) if d_ else 'n/a'} | {gap} | "
                        f"{w_['acc_lenient']:.0%} | {w_['no_answer_tag']:.0%} |"
                    )
            lines.append("")
    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWrote {csv_path} and {md_path}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="Hugging Face model ids")
    p.add_argument("--adapter", default=None, help="Optional LoRA adapter dir to apply to the model")
    p.add_argument("--backend", choices=["hf", "oracle"], default="hf")
    p.add_argument("--n-per-cell", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026, help="Eval seed (keep it different from the training seed)")
    p.add_argument("--instruction-language", choices=["hi", "en", "both"], default="hi")
    p.add_argument("--no-digits-control", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--out", default="results/baseline")
    args = p.parse_args(argv)
    # Check before loading any model: a missing adapter usually means training failed earlier.
    if args.adapter and not os.path.isfile(os.path.join(args.adapter, "adapter_config.json")):
        p.error(
            f"no adapter_config.json in --adapter {args.adapter!r}; train/grpo_train.py writes it "
            "only after training finishes, so check that the training run completed"
        )
    return args


if __name__ == "__main__":
    run(parse_args())

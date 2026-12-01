# hindi-number-gym

A [Reasoning Gym](https://github.com/open-thought/reasoning-gym) task for training and evaluating language models on **numbers written as Hindi words**, with fully verifiable answers for reinforcement learning (RLVR / GRPO).

```python
import hindi_number_gym  # registers the task
import reasoning_gym

data = reasoning_gym.create_dataset("hindi_number_arithmetic", size=100, seed=42,
                                    max_value=99_999, min_terms=2, max_terms=3)
item = data[0]
data.score_answer("<model's answer>", item)  # 1.0 or 0.0
```

## Why this task

Hindi makes numbers harder to read than English does, in two ways:

* **Every number from 1 to 99 is its own word.** In English, 47 is "forty" + "seven". In Hindi it is *सैंतालीस*, 67 is *सड़सठ*, 79 is *उन्यासी*: a model has to know a hundred mostly irregular forms rather than a few rules.
* **Large numbers use the Indian scale**: सौ (100), हज़ार (1,000), लाख (1,00,000), करोड़ (1,00,00,000). For example, 3,45,67,890 is *तीन करोड़ पैंतालीस लाख सड़सठ हज़ार आठ सौ नब्बे*.

Reasoning Gym's 100-plus built-in tasks are all in English, and the [Multilingual Reasoning Gym](https://arxiv.org/abs/2603.10793) extends them to 14 languages, including Bengali and Telugu but not Hindi. This task adds Hindi and is about something translation alone doesn't test: reading the number words themselves.

## Example questions

Real outputs from the generator (`seed=42`):

| Setting | Question | Answer |
|---|---|---|
| Convert, up to 99 | नीचे शब्दों में लिखी संख्या को अंकों में लिखिए: **चौवन** | 54 |
| Convert, up to 99 crore | नीचे शब्दों में लिखी संख्या को अंकों में लिखिए: **दो करोड़ अड़सठ लाख पचपन हज़ार तिरानवे** | 26855093 |
| 2 terms | सैंतीस हज़ार चार सौ अट्ठानवे और इक्यानवे हज़ार दो सौ छप्पन का योग कितना है? | 128754 |
| 3 terms | तीन हज़ार दो सौ उन्यासी से शुरू कीजिए। फिर उसमें सत्तानवे हज़ार एक सौ सत्तानवे जोड़िए। फिर उसमें से छत्तीस हज़ार उनचास घटाइए। अंतिम परिणाम क्या है? | 64427 |
| Same, digits control | 3279 से शुरू कीजिए। फिर उसमें 97197 जोड़िए। फिर उसमें से 36049 घटाइए। अंतिम परिणाम क्या है? | 64427 |
| Same, English instructions | Start with तीन हज़ार दो सौ उन्यासी. Then add सत्तानवे हज़ार एक सौ सत्तानवे. Then subtract छत्तीस हज़ार उनचास. What is the final result? | 64427 |

Every question ends with an instruction to answer in digits only.

## Design

**Difficulty settings** (all on `HindiNumberArithmeticConfig`, with a matching Reasoning Gym curriculum):

| Setting | What it controls |
|---|---|
| `max_value` | Largest number: 99, 999, 99,999 (thousands), 99,99,999 (lakhs), 99,99,99,999 (crores) |
| `min_terms`, `max_terms` | 1 term = convert words to digits; 2 = add or subtract; 3-6 = a chain of steps |
| `instruction_language` | Question text in Hindi (`"hi"`) or English (`"en"`); numbers stay in Hindi words |
| `number_format` | `"words"` (default) or `"digits"`, the control condition below |
| `spelling_variants` | Also use other accepted spellings, e.g. छः / छह for 6, to test robustness |

**The digits control.** With `number_format="digits"`, the identical problem is shown with ordinary digits. The same seed always yields the same numbers and operations whatever the presentation (this is tested), so for any model, *accuracy with digits minus accuracy with Hindi words* measures how much it loses to reading Hindi numbers, separately from how good it is at arithmetic. The English-instructions setting works the same way and separates "reading Hindi number words" from "understanding Hindi instructions".

**Checking the Hindi spellings.** The words for 0-99 were checked against two independent references: the [`indic-numtowords`](https://pypi.org/project/indic-numtowords/) library and the table on Wikipedia's [Hindustani numerals](https://en.wikipedia.org/wiki/Hindustani_numerals) page. The library agrees on 95 of 100; for the other 5 (18, 44, 66, 67, 88) it uses a different accepted spelling, and the version used here is the one Wikipedia gives. Every alternative spelling is kept in `VARIANTS`. The tests also take the library's spelling of 3,000 random numbers up to 99 crore and check this package reads each back to the right value, which validates how सौ / हज़ार / लाख / करोड़ combine independently of this code.

**Scoring.** Binary: 1.0 if the answer is exactly the right integer, else 0.0. Accepted: Devanagari digits (१२३), Indian or international comma grouping, surrounding spaces, and a trailing full stop or danda (।). Anything else, including the answer written back in words, scores 0.

## Results

*Pending: run `notebooks/kaggle_baseline_and_grpo.ipynb` on a free Kaggle GPU and paste `results/*/summary.md` here.*

The evaluation reports, for each model: accuracy by number size (up to 99 / 99,999 / 99 crore) × task (convert / 2 terms / 3-4 terms), the same problems in digits, the gap between the two, and 95% confidence intervals (50 problems per cell by default). Training problems are generated from seeds that never overlap the evaluation seeds, so trained models are never scored on problems they saw.

| Model | Convert (≤99) | Convert (≤99 crore) | 2 terms, words vs digits | 3-4 terms, words vs digits |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | | | | |
| Qwen2.5-1.5B-Instruct | | | | |
| Qwen2.5-0.5B + GRPO (200 steps) | | | | |

## Running it

```bash
pip install -e ".[test]"
pytest                     # 66 tests, a few seconds

# Baseline evaluation (needs a GPU; see the Kaggle notebook for a one-click version)
pip install -e ".[eval]"
python eval/run_eval.py --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
    --n-per-cell 50 --out results/baseline

# GRPO with LoRA (TRL), then the same evaluation on the trained adapter
pip install -e ".[train]"
CUDA_VISIBLE_DEVICES=0 python train/grpo_train.py --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 200 --out runs/grpo-0.5b
python eval/run_eval.py --models Qwen/Qwen2.5-0.5B-Instruct --adapter runs/grpo-0.5b/adapter \
    --n-per-cell 50 --out results/after_grpo

# Check the evaluation pipeline without a GPU
python eval/run_eval.py --backend oracle --models oracle --n-per-cell 20 --out results/smoke
```

Useful flags: `--instruction-language both` runs the Hindi and English versions; `--no-digits-control` skips the control cells.

## Limitations

* The question templates have not yet been reviewed by a second native speaker.
* Numbers are drawn uniformly up to `max_value`, so the highest levels are dominated by large numbers.
* "Strict" accuracy needs the answer inside `<answer>` tags; small models sometimes skip them, so a lenient score (last number in the response) is reported alongside it.
* GRPO results come from one short run on one seed.

## License

Apache-2.0, the same as Reasoning Gym.

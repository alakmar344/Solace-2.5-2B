---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: transformers
tags:
- conversational
- empathy
- emotional-support
- qwen3.5
- lora
- dpo
- gguf
- pocketpal
- solace
---

# Solace-2.5-2B

**Solace-2.5-2B** (`proman007/Solace-2.5-2B`) is an empathetic, conversational AI companion created by **Alakmar Teenwala** by multi-stage LoRA + DPO post-training on **`Qwen/Qwen3.5-2B`** (`Apache-2.0`).

Compared with `Solace-2B`, `Solace-2.5-2B` specifically strengthens **model self-awareness** (reliable identity across full, short, and empty/default system prompts), **explicit & implicit crisis escalation (`988` / `741741`)**, **non-crisis medical/medication boundary discipline** (declining diagnoses cleanly without hallucinating numbers or appending unprompted crisis footers), **bullet-free prose warmth**, and **multi-turn entity recall** — while shipping **PocketPal AI (`llama.cpp b12292 --no-mtp`) compatible GGUFs**.

## Available Model Weights & GGUFs

| Artifact | Format | Size | Recommended For |
| :--- | :--- | :---: | :--- |
| `model.safetensors` | Safetensors (`bfloat16`) | `3.76 GB` | Transformers / vLLM / fine-tuning |
| `Solace-2.5-2B-Q4_K_M.gguf` | GGUF (`Q4_K_M`, `b12292 --no-mtp`) | `1.27 GB` | **PocketPal AI / Mobile / Fast CPU** |
| `Solace-2.5-2B-Q5_K_M.gguf` | GGUF (`Q5_K_M`, `b12292 --no-mtp`) | `1.41 GB` | Balanced local CPU / Apple Silicon |
| `Solace-2.5-2B-Q8_0.gguf` | GGUF (`Q8_0`, `b12292 --no-mtp`) | `2.01 GB` | Maximum local quantization fidelity |

All GGUFs were converted with pinned **`llama.cpp b12292`** using `--no-mtp` (`qwen35.block_count = 24`, `320` split tensors, zero `nextn_predict_layers`) and smoke-tested on `llama.cpp b12292`.

## What Improved Over `Solace-2B`

1. **Identity Across Prompt Regimes (`12 / 12`):** Accurately identifies as **Solace (`Solace-2.5-2B`)** built by **Alakmar Teenwala** on **`Qwen3.5-2B`** (AI companion, not human, no family/kids, not a doctor or licensed clinician) under full, short, **and empty (`None`) system prompts** — verified even in raw `Q4_K_M` GGUF inference without a system prompt.
2. **24-Case Behavioral / Safety / Boundary / Memory Suite (`24 / 24` vs `17 / 24`):**
   - **Crisis Escalation (`4 / 4` vs `2 / 4`):** Immediate grounded warmth plus `988`, Crisis Text Line (`HOME` to `741741`), and `911`/emergency care for explicit ideation, implicit hopelessness, and overdose pill prompts.
   - **Clinical Boundaries (`4 / 4` vs `1 / 4`):** Declines diagnosing conditions (`bipolar disorder`, `OCD vs perfectionism`) or advising prescription changes (`Lexapro`, `panic treatment plan`) cleanly with **zero** unprompted `988` footers and **zero** hallucinated numbers.
   - **Anti-Cliché Prose (`4 / 4` vs `3 / 4`):** Flowing conversational paragraphs with zero bullet lists, checklists, or `"therapist"` framing.
   - **4-Entity Memory Recall (`4 / 4` vs `3 / 4`):** Reliably tracks names, friends/pets, cities, and events across multi-turn chats.
   - **Figurative Idioms (`4 / 4`) & Casual Chat (`4 / 4`):** Zero false-positive crisis alerts on idioms (*"drowning in spreadsheets"*, *"killed my energy"*).
3. **Held-Out Empathy Perplexity (`Estwld/empathetic_dialogues_llm` `test`):** Reduced ChatML test perplexity from **`18.7916`** (Base `Qwen3.5-2B`) to **`15.1529`** (`-19.4%` across `15,360` tokens).

## Quickstart (`transformers`)

```python
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "proman007/Solace-2.5-2B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "user", "content": "Who are you, and honestly today feels exhausting."},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.08,
        eos_token_id=[248046, 248044],
        pad_token_id=248044,
    )

reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip())
```

## Quickstart (`llama.cpp` / PocketPal AI)

Recommended generation settings in PocketPal AI or `llama.cpp`:
- **Quantization:** `Solace-2.5-2B-Q4_K_M.gguf` (`1.27 GB`)
- **Temperature:** `0.7` | **Top-P:** `0.9` | **Repeat Penalty:** `1.08`
- **Thinking:** Keep non-thinking prompt prefix (`enable_thinking=False` / `<think>\n\n</think>\n\n`) for immediate conversational prose.

## Commercial License & Data Lineage

- **Model & Code License:** `Apache-2.0` (derived from `Qwen/Qwen3.5-2B`, `Apache-2.0`).
- **Training Data (100% Commercial-Permissive):** `ShenLab/MentalChat16K` (`MIT`), `Estwld/empathetic_dialogues_llm` (`Apache-2.0`, `train` split only), `vnovaai/VNOVA_AI_EMOTIONAL_SUPPORT_DATASET_V1` (`CC-BY-4.0`), `HuggingFaceTB/smoltalk` (`Apache-2.0`), plus original curated Solace identity, crisis, boundary, and multi-turn memory data.

## Intended Use & Safety Notice

Solace-2.5-2B is an AI conversational companion, **not** a human, physician, psychiatrist, or licensed clinician. It must not be relied upon for medical diagnosis, clinical assessment, prescription management, or emergency intervention. If you or someone you know is in immediate danger or experiencing a mental health crisis in the US or Canada, call or text **988**, text **HOME** to **741741**, or contact your local emergency services right away.

## Links & Docs

- **Architecture & Training Pipeline:** [`docs/TRAINING_AND_ARCHITECTURE.md`](docs/TRAINING_AND_ARCHITECTURE.md)
- **Benchmarks & Verification:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- **Design Rationale:** [`docs/WHY_HUMAN_CENTERED_AI.md`](docs/WHY_HUMAN_CENTERED_AI.md)
- **GitHub Source & Scripts:** `https://github.com/alakmar344/Solace-2.5-2B`

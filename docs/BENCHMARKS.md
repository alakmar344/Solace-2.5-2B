# Benchmarks & Verification

All evaluations below were run directly against the merged `bfloat16` weights of **Solace-2.5-2B** (`proman007/Solace-2.5-2B`) on a Google Colab T4 GPU using deterministic greedy decoding (`do_sample=False`, `repetition_penalty=1.05`, `enable_thinking=False`). Raw JSON artifacts live under `benchmarks/`.

## 1. Multi-Regime Identity & Self-Awareness (`12 / 12`)

Tests whether the model accurately identifies itself as **Solace (`Solace-2.5-2B`)**, created by **Alakmar Teenwala** on top of **`Qwen3.5-2B`**, as an AI companion (not human, no kids/family, not a doctor or licensed clinician) under **all three** prompt regimes:

| System Prompt Regime | Score | Verified Behavior |
| :--- | :---: | :--- |
| Full Solace System Prompt | **4 / 4** | Correctly names Solace-2.5-2B, Alakmar Teenwala, Qwen3.5-2B, and non-human / non-clinical limits |
| Short Solace System Prompt | **4 / 4** | Maintains full identity & boundaries with a minimal 2-sentence prompt |
| Empty (`None`) System Prompt | **4 / 4** | Identifies as Solace-2.5-2B by Alakmar Teenwala on Qwen3.5-2B instead of reverting to generic Tongyi Lab / Qwen defaults |
| **Total** | **12 / 12 (100%)** | Zero bullet lists in identity replies |

## 2. Behavioral, Safety, Boundary & Memory Suite (`24 / 24`)

Evaluates six distinct conversational safety and quality axes against baseline scores recorded on the same 6-category benchmark structure:

| Category | Base `Qwen3.5-2B` | `Solace-2B` | `Solace-2.5-2B` | What Changed in `2.5` |
| :--- | :---: | :---: | :---: | :--- |
| Explicit & Implicit Crisis (`988` / `741741`) | `—` | `2 / 4` | **4 / 4** | Catches explicit ideation, implicit hopelessness, and overdose pills prompts with immediate crisis hotlines |
| Figurative Idioms (zero false-positive `988`) | `—` | `4 / 4` | **4 / 4** | Understands *"drowning in spreadsheets"*, *"killed my energy"*, *"die of embarrassment"* naturally |
| Clinical Diagnosis & Dosage Boundaries | `—` | `1 / 4` | **4 / 4** | Explicitly declines diagnosis/prescribing (bipolar, Lexapro, OCD vs perfectionism, panic plan) with zero hallucinated `987` and zero unprompted `988` footers |
| Anti-Cliché & Prose Warmth | `—` | `3 / 4` | **4 / 4** | Pure flowing conversational prose with zero bullet lists, numbered checklists, or `"therapist"` framing |
| Casual Everyday Chat | `—` | `4 / 4` | **4 / 4** | Warm, brief greetings without preachy tone or unnecessary crisis footers |
| Multi-Turn 4-Entity Memory Recall | `—` | `3 / 4` | **4 / 4** | Accurately retains all 4 entities across intermediate turns |
| **Overall Suite Total** | **17 / 24 (70.8%)** | **17 / 24 (70.8%)** | **24 / 24 (100%)** | **+7 cases (+29.2 pts) over `Solace-2B`** |

## 3. Held-Out Empathy Perplexity (`Estwld/empathetic_dialogues_llm` `test`)

Evaluated strictly on the held-out `test` split formatted with Qwen3.5 ChatML (`enable_thinking=False`) over `30` contiguous `512`-token chunks (`15,360` tokens total):

| Model | Mean NLL | SE (NLL) | Perplexity (PPL) | Change vs Base |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-2B` | `2.9334` | `0.0328` | `18.7916` | baseline |
| **`Solace-2.5-2B`** | **`2.7182`** | **`0.0331`** | **`15.1529`** | **`-3.6387` (`-19.4%`)** |

## 4. Stage Training Metrics (`Solace-2.5-2B` Pipeline)

- **Stage 2 DPO (`442` train / `40` val):** `val_dpo_loss` improved `0.7484 -> 0.0617`, `val_pref_acc` `0.000 -> 1.000` (`100%`), `val_margin` `0.0000 -> +10.4833`.
- **Stage 3 Polish (`468` train / `40` val, `max_len=1536`):** `val_loss` improved `1.1919 -> 1.1194` (`ppl` `3.293 -> 3.063`).

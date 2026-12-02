# Training Pipeline & Architecture

**Solace-2.5-2B** (`proman007/Solace-2.5-2B`) is a three-stage LoRA post-training pipeline on **`Qwen/Qwen3.5-2B`** (`Apache-2.0`, 24 layers, hybrid Gated DeltaNet linear-attention + GQA causal language model).

## 1. Model Architecture & Tokenization

- **Base Model:** `Qwen/Qwen3.5-2B` (`1,881,825,088` base parameters, `bfloat16` export, `vocab_size = 248,320`).
- **Linear + Full Attention LoRA Adaptation:** LoRA adapters target all dense attention/MLP projections and Gated DeltaNet projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`).
- **Prompt & Thinking Configuration:** Trained and evaluated with Qwen3.5 ChatML formatting and `enable_thinking=False` (`<think>\n\n</think>\n\n` handled cleanly by assistant-only loss masking) so replies open cleanly in direct conversational prose.
- **EOS / Generation Config:** `eos_token_id = [248046, 248044]`, `pad_token_id = 248044`, default sampling `temperature = 0.7`, `top_p = 0.9`, `repetition_penalty = 1.08`, `max_new_tokens = 768`.

## 2. Three-Stage Training Pipeline (Google Colab T4, 15.3 GB VRAM)

To fit Qwen3.5's `248,320`-entry LM head inside a 15 GB T4 without OOM:
- Stages 1 and 3 compute chunked (`128`-token slice) FP32 cross-entropy loss and gradients with explicit `autograd.grad` backpropagation into `last_hidden_state`.
- Stage 2 precomputes Stage 1 reference log-probabilities once on CPU before attaching LoRA and uses gradient-checkpointed `128`-token chunked `log_softmax` during optimization.

| Stage | Objective | Train / Val | LoRA | Schedule & Hyperparameters |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 1** | Empathetic prose SFT + multi-prompt grounding (`SYS_FULL`, `SYS_SHORT`, empty) | `1004 / 60` | `r=32, alpha=64` | `1` epoch, `max_len=1024`, `lr=1.2e-4` cosine, `grad_accum=8` |
| **Stage 2** | Contrastive DPO + NLL regularization targeting crisis recall, boundary discipline, anti-cliché prose, and Solace identity | `442 / 40` | `r=16, alpha=32` | `1` epoch, `max_len=1024`, `beta=0.08`, `nll_coef=0.05`, `lr=3e-5` cosine, `grad_accum=8` |
| **Stage 3** | Long-context (`1536`), 4-entity multi-turn memory recall, identity transitions, and `bfloat16` export | `468 / 40` | `r=16, alpha=32` | `1` epoch, `max_len=1536`, `lr=4.5e-5` cosine, `grad_accum=8` |

## 3. Commercially Permissive Data Lineage

Every external corpus used in `scripts/prepare_datasets.py` permits commercial derivative weights:
- `ShenLab/MentalChat16K` (`MIT`)
- `Estwld/empathetic_dialogues_llm` (`Apache-2.0`, `train` split only; `test` strictly held out for PPL eval)
- `vnovaai/VNOVA_AI_EMOTIONAL_SUPPORT_DATASET_V1` (`CC-BY-4.0`)
- `HuggingFaceTB/smoltalk` (`everyday-conversations`, `Apache-2.0`)

Curated `Solace-2.5-2B` anchors add multi-prompt self-awareness (`Solace-2.5-2B` built by Alakmar Teenwala on `Qwen3.5-2B`), explicit/implicit crisis intervention (`988`, `741741`, `911`), medical diagnosis/dosage boundaries without unprompted crisis footers, figurative idiom resilience, and 4-entity multi-turn recall.

## 4. PocketPal AI / `llama.cpp` GGUF Compatibility (`b12292 --no-mtp`)

Mobile apps based on `llama.rn` (including PocketPal AI using `llama.cpp b12292`) reject Qwen3.5 fine-tune GGUFs converted with newer `llama.cpp` defaults when `qwen35.nextn_predict_layers=1` expects missing `blk.24.*` MTP weights or uses incompatible tensor packing. Quantized GGUFs for `Solace-2.5-2B` are converted directly from `bfloat16` weights with pinned **`llama.cpp b12292`** (`convert_hf_to_gguf.py --outtype bf16 --no-mtp` + `llama-quantize`), producing `qwen35.block_count=24` and matching the canonical `320`-tensor layout.

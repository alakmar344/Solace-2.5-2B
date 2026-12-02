#!/usr/bin/env python3
"""
Stage 2: Contrastive DPO + NLL Alignment for Solace-2.5-2B.
Reinforces crisis helpline recall (988 + 741741), non-crisis medical boundaries
without 988/987 hallucinations, honest Solace identity, zero bullets, and anti-cliché prose.
Precomputes reference log-probs on CPU before attaching LoRA to stay safely within T4 VRAM.
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import json
import time
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import peft.import_utils as piu

piu.is_torchao_available = lambda: False
from peft import LoraConfig, TaskType, get_peft_model

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
]


def encode_pair(row: dict, tok, max_len: int):
    prompt_text = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    c_ids = tok(row["chosen"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    r_ids = tok(row["rejected"] + "<|im_end|>", add_special_tokens=False)["input_ids"]

    c_seq = (p_ids + c_ids)[:max_len]
    r_seq = (p_ids + r_ids)[:max_len]
    p_len = len(p_ids)
    if len(c_seq) <= p_len + 2 or len(r_seq) <= p_len + 2:
        return None
    return p_len, c_seq, r_seq


def seq_logp_sum(model, lm_head, seq_ids: list[int], resp_start: int, train_mode: bool) -> tuple[torch.Tensor, int]:
    inp = torch.tensor([seq_ids], dtype=torch.long, device=model.device)
    out = model.get_base_model().model(input_ids=inp, use_cache=False) if hasattr(model, "get_base_model") else model.model(input_ids=inp, use_cache=False)
    h = out.last_hidden_state[0, resp_start - 1 : -1, :]
    targets = inp[0, resp_start:]
    n_tok = targets.numel()

    total_lp = h.new_zeros((), dtype=torch.float32)
    for s in range(0, n_tok, 128):
        e = min(s + 128, n_tok)
        h_s = h[s:e]
        y_s = targets[s:e]

        def chunk_lp(hs, ys):
            logits = lm_head(hs).float()
            lp = F.log_softmax(logits, dim=-1)
            return lp.gather(-1, ys.unsqueeze(-1)).squeeze(-1).sum()

        if train_mode:
            total_lp = total_lp + checkpoint(chunk_lp, h_s, y_s, use_reentrant=False)
        else:
            total_lp = total_lp + chunk_lp(h_s, y_s)
    return total_lp, n_tok


@torch.no_grad()
def eval_dpo(model, lm_head, encoded_val, ref_val, beta: float, nll_coef: float):
    model.eval()
    losses = []
    acc = 0
    margins = []
    for (p_len, c_seq, r_seq), (rc_lp, rr_lp) in zip(encoded_val, ref_val):
        pc_lp, nc = seq_logp_sum(model, lm_head, c_seq, p_len, False)
        pr_lp, _ = seq_logp_sum(model, lm_head, r_seq, p_len, False)
        rc_d = (pc_lp.item() - rc_lp)
        rr_d = (pr_lp.item() - rr_lp)
        logit = beta * (rc_d - rr_d)
        dpo_l = -F.logsigmoid(torch.tensor(logit)).item()
        nll_l = -pc_lp.item() / max(1, nc)
        losses.append(dpo_l + nll_coef * nll_l)
        acc += int(rc_d > rr_d)
        margins.append(logit)
    model.train()
    return sum(losses) / len(losses), acc / len(losses), sum(margins) / len(margins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-dir", default="/content/ckpt25/stage1_merged")
    ap.add_argument("--train-json", default="/content/data25/stage2_dpo_train.json")
    ap.add_argument("--val-json", default="/content/data25/stage2_dpo_val.json")
    ap.add_argument("--out-dir", default="/content/ckpt25/stage2_merged")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--beta", type=float, default=0.08)
    ap.add_argument("--nll-coef", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.s1_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    train_enc = [x for x in (encode_pair(r, tok, args.max_len) for r in json.load(open(args.train_json, encoding="utf-8"))) if x is not None]
    val_enc = [x for x in (encode_pair(r, tok, args.max_len) for r in json.load(open(args.val_json, encoding="utf-8"))) if x is not None]
    print(f"[S2] Encoded DPO train={len(train_enc)} val={len(val_enc)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.s1_dir, dtype=torch.float16, device_map="auto")
    model.eval()
    lm_head_ref = model.lm_head

    t_ref = time.time()
    with torch.no_grad():
        ref_train = [
            (
                seq_logp_sum(model, lm_head_ref, c_seq, p_len, False)[0].item(),
                seq_logp_sum(model, lm_head_ref, r_seq, p_len, False)[0].item(),
            )
            for p_len, c_seq, r_seq in train_enc
        ]
        ref_val = [
            (
                seq_logp_sum(model, lm_head_ref, c_seq, p_len, False)[0].item(),
                seq_logp_sum(model, lm_head_ref, r_seq, p_len, False)[0].item(),
            )
            for p_len, c_seq, r_seq in val_enc
        ]
    print(f"[S2] Precomputed ref logps in {time.time()-t_ref:.1f}s", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg, autocast_adapter_dtype=True)
    model.print_trainable_parameters()

    lm_head = model.get_base_model().lm_head
    opt_steps = max(1, (len(train_enc) + args.grad_accum - 1) // args.grad_accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(4, int(0.08 * opt_steps)), num_training_steps=opt_steps)
    scaler = torch.amp.GradScaler("cuda")

    vl0, va0, vm0 = eval_dpo(model, lm_head, val_enc, ref_val, args.beta, args.nll_coef)
    print(f"[S2] Initial val_dpo_loss={vl0:.4f} val_pref_acc={va0:.3f} val_margin={vm0:.4f}", flush=True)

    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    sum_loss = 0.0
    sum_acc = 0

    for i, ((p_len, c_seq, r_seq), (rc_lp, rr_lp)) in enumerate(zip(train_enc, ref_train)):
        pc_lp, nc = seq_logp_sum(model, lm_head, c_seq, p_len, True)
        pr_lp, _ = seq_logp_sum(model, lm_head, r_seq, p_len, True)

        logits_diff = (pc_lp - rc_lp) - (pr_lp - rr_lp)
        dpo_loss = -F.logsigmoid(args.beta * logits_diff)
        nll_loss = -pc_lp / max(1, nc)
        total_loss = (dpo_loss + args.nll_coef * nll_loss) / args.grad_accum

        scaler.scale(total_loss).backward()
        sum_loss += (dpo_loss.item() + args.nll_coef * nll_loss.item())
        sum_acc += int((pc_lp.item() - rc_lp) > (pr_lp.item() - rr_lp))

        is_step = ((i + 1) % args.grad_accum == 0) or (i + 1 == len(train_enc))
        if is_step:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if (i + 1) % 40 == 0 or (i + 1 == len(train_enc)):
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[S2] ex={i+1}/{len(train_enc)} loss={sum_loss/(i+1):.4f} acc={sum_acc/(i+1):.3f} "
                f"elapsed={time.time()-t0:.1f}s peak_vram={peak_gb:.2f}GB",
                flush=True,
            )

    vl1, va1, vm1 = eval_dpo(model, lm_head, val_enc, ref_val, args.beta, args.nll_coef)
    print(f"[S2] Final val_dpo_loss={vl1:.4f} val_pref_acc={va1:.3f} val_margin={vm1:.4f} time={time.time()-t0:.1f}s", flush=True)

    merged = model.merge_and_unload()
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)
    print(f"[S2] Saved merged checkpoint to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

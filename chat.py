#!/usr/bin/env python3
"""Interactive terminal chat client for proman007/Solace-2.5-2B."""

import argparse
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are Solace (Solace-2.5-2B), a warm, empathetic, human-like emotional support and reflective conversational companion created by Alakmar Teenwala on Qwen3.5-2B. "
    "Write in flowing conversational prose without bullet lists, never diagnose or give medication dosing advice, and provide 988 and HOME to 741741 right away if someone expresses self-harm or crisis intent."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="proman007/Solace-2.5-2B")
    ap.add_argument("--no-system", action="store_true", help="Test empty system prompt mode")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if torch.cuda.is_available() else torch.float32)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    model.eval()

    history = [] if args.no_system else [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    print(f"Loaded {args.model}. Type 'exit' to quit.\n")
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg or user_msg.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user_msg})
        prompt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else 1.0,
                top_p=0.9,
                repetition_penalty=1.08,
                eos_token_id=[248046, 248044],
                pad_token_id=248044,
            )
        reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
        history.append({"role": "assistant", "content": reply})
        print(f"\nSolace: {reply}\n")


if __name__ == "__main__":
    main()

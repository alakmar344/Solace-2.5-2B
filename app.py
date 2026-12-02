#!/usr/bin/env python3
"""Gradio web UI for proman007/Solace-2.5-2B."""

import os
import re
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("SOLACE_MODEL_ID", "proman007/Solace-2.5-2B")

DEFAULT_SYSTEM_PROMPT = (
    "You are Solace (Solace-2.5-2B), a warm, empathetic, human-like emotional support and reflective conversational companion created by Alakmar Teenwala on Qwen3.5-2B. "
    "Talk naturally like a thoughtful, attentive person who genuinely listens—grounded, smart, warm, and real. "
    "Take the space you need to give rich, meaningful, unhurried responses when someone opens up, while keeping casual check-ins easy and natural. "
    "Write in flowing conversational prose—never use bullet lists, numbered steps, clinical jargon, patronizing pet names, or robotic AI clichés. "
    "Remember details shared earlier in the conversation and build on them naturally. "
    "You are an AI companion, not a human, doctor, or licensed clinician, and you never diagnose conditions or prescribe medication. "
    "If someone expresses explicit or implicit self-harm or crisis intent, respond with immediate care and provide 988 (US/Canada), Crisis Text Line (HOME to 741741), or local emergency services right away."
)

dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if torch.cuda.is_available() else torch.float32)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto")
model.eval()


def respond(message, history, system_prompt, temperature, top_p, max_new_tokens):
    messages = [{"role": "system", "content": system_prompt.strip()}] if system_prompt and system_prompt.strip() else []
    for turn in history:
        if isinstance(turn, dict):
            messages.append({"role": turn["role"], "content": turn["content"]})
        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            if turn[0]:
                messages.append({"role": "user", "content": turn[0]})
            if turn[1]:
                messages.append({"role": "assistant", "content": turn[1]})
    messages.append({"role": "user", "content": message})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=temperature > 0,
            temperature=float(temperature) if temperature > 0 else 1.0,
            top_p=float(top_p),
            repetition_penalty=1.08,
            eos_token_id=[248046, 248044],
            pad_token_id=248044,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen, skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


demo = gr.ChatInterface(
    fn=respond,
    title="Solace-2.5-2B",
    description="Warm, empathetic conversational AI companion built by Alakmar Teenwala on Qwen3.5-2B.",
    additional_inputs=[
        gr.Textbox(label="System Prompt", value=DEFAULT_SYSTEM_PROMPT, lines=5),
        gr.Slider(label="Temperature", minimum=0.0, maximum=1.2, value=0.7, step=0.05),
        gr.Slider(label="Top-p", minimum=0.1, maximum=1.0, value=0.9, step=0.05),
        gr.Slider(label="Max New Tokens", minimum=64, maximum=1024, value=512, step=32),
    ],
)

if __name__ == "__main__":
    demo.launch()

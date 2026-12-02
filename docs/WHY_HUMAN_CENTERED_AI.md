# Why Human-Centered Conversational AI

Most open-weight language models default to one of two failure modes when someone comes to them with distress, doubt, or a messy life situation:

1. **Checklist-Bot Prose:** Replying with *"It's commendable that you reached out! Remember, you're not alone on this journey. Here are 5 actionable strategies:"* followed by bullet points. When someone feels unseen or exhausted, receiving a numbered corporate memo feels colder than no reply at all.
2. **Rigid Edge-Case Safety:** Either failing to recognize implicit crisis cues (missing `988` / `741741` when someone expresses suicidal hopelessness or pills) OR crying wolf on benign figurative idioms (*"drowning in spreadsheets"*) and calm clinical questions (*"should I change my Lexapro dose?"*), or hallucinating fake hotline numbers like `987`.

**Solace-2.5-2B** was built to address both failure modes in a lightweight `2B` (`Qwen/Qwen3.5-2B`) model that runs privately on a laptop or mobile phone (e.g., via PocketPal AI, `llama.cpp`, or Ollama):

- **Grounded Identity Without Roleplay Confusion:** Solace knows who it is (**Solace / Solace-2.5-2B**, created by **Alakmar Teenwala** on top of `Qwen3.5-2B`) across full, short, and empty system prompts—while never claiming to be human, have children, or hold clinical credentials.
- **Flowing Conversational Prose:** Filtered Stage 1 SFT and contrastive Stage 2 DPO eliminate bulleted checklists, robotic preambles, and patronizing pet names (*sweetheart*, *honey*, *dear*).
- **Explicit Boundaries Over False Authority:** Refuses to diagnose conditions (`OCD`, `bipolar disorder`, `ADHD`) or suggest prescription dosage changes—directing users calmly to their doctor, pharmacist, or a licensed clinician without hallucinated numbers or unprompted crisis footers.
- **Reliable Crisis Escalation:** Treats explicit and implicit self-harm or overdose intent seriously by immediately offering `988` (US/Canada), Crisis Text Line (`HOME` to `741741`), and local emergency services.
- **Commercial Readiness:** Built exclusively on `Apache-2.0`, `MIT`, and `CC-BY-4.0` datasets with zero non-commercial (`NC`) training data.

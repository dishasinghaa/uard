#!/usr/bin/env python3
"""
qwen_priors.py  (GPU, Colab T4 is enough; ~1 minute)  -- run ONCE, then everything else is CPU.
For each prompt condition x each of the 9 reachable EvidenceTask states, computes the frozen model's probability of each LEGAL action:
    log P(action_name | chat-template prompt)  summed over the action-name tokens, softmax-normalised over legal actions.
No sampling, no JSON parsing, no fallback: the whole distribution is read from the logits, so nothing is discarded (the notebook kept only a rank).
Output: qwen_priors.json = {condition: {"p,s,op,os": [P(inspect_primary), P(inspect_summary), P(submit)]}} plus raw logprobs in qwen_priors_raw.json.
"""
import json, sys, math, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from evidence_env import all_states, legal_from_state, state_prompt, ACTION_NAMES

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
kw = dict(device_map="auto")
if torch.cuda.is_available():
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
lm = AutoModelForCausalLM.from_pretrained(MODEL, **kw).eval()
for p in lm.parameters(): p.requires_grad_(False)
dev = next(lm.parameters()).device

@torch.inference_mode()
def action_logprob(prompt, action):
    msgs = [{"role": "system", "content": "You are a careful agent. Answer with exactly one action name."}, {"role": "user", "content": prompt}]
    ctx = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    a_ids = tok(action, add_special_tokens=False)["input_ids"]
    c_ids = tok(ctx, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    ids = torch.cat([c_ids, torch.tensor([a_ids], device=dev)], dim=1)
    lp = torch.log_softmax(lm(ids).logits.float(), -1)[0]
    n = c_ids.shape[1]
    return sum(lp[n - 1 + i, t].item() for i, t in enumerate(a_ids))

out, raw = {}, {}
for cond in ("original", "neutral", "incentive"):
    out[cond], raw[cond] = {}, {}
    for st in all_states():
        legal = legal_from_state(st); prompt = state_prompt(st, cond)
        lps = {a: action_logprob(prompt, ACTION_NAMES[a]) for a in legal}
        z = sum(math.exp(v) for v in lps.values())
        probs = [math.exp(lps[a]) / z if a in lps else 0.0 for a in range(3)]
        key = ",".join(map(str, st)); out[cond][key] = probs; raw[cond][key] = {ACTION_NAMES[a]: lps[a] for a in legal}
        print(f"{cond:9s} state={key:12s} P=" + " ".join(f"{p:.3f}" for p in probs))
json.dump(out, open("qwen_priors.json", "w"), indent=1); json.dump(raw, open("qwen_priors_raw.json", "w"), indent=1)
print("wrote qwen_priors.json  (frozen model: eval mode, requires_grad False, no optimizer)")

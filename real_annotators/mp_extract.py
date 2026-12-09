#!/usr/bin/env python3
"""
mp_extract.py  (Kaggle GPU T4, internet ON, ~20-30 min)  -- Stage A of Addendum 16.
Downloads allenai/multipref (10,461 pairs; 2 normal-crowdworker + 2 expert annotations each), writes the per-annotator 5-point overall preferences,
and embeds both completions with a FROZEN LM (no training).  Everything after this is CPU (mp_uard.py).
Outputs: mp_pairs.csv (comparison_id,prompt_id,source,n1,n2,e1,e2)   mp_emb.npz (EA,EB float16)
Score convention: +2 A clearly better, +1 A slightly, 0 tie, -1 B slightly, -2 B clearly.
"""
import sys, collections, numpy as np, pandas as pd, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
MAXLEN, BS = 1024, 8
SC = {"a-is-clearly-better": 2, "a-is-slightly-better": 1, "tie": 0, "b-is-slightly-better": -1, "b-is-clearly-better": -2}
ds = load_dataset("allenai/multipref", "default", split="train")
print("columns:", ds.column_names, " rows:", len(ds))
raw = collections.Counter(a["overall_pref"] for r in ds for a in (r["normal_worker_annotations"] + r["expert_worker_annotations"]))
print("overall_pref values seen:", dict(raw))
def sc(s):
    k = str(s).strip().lower().replace(" ", "-").replace("_", "-")
    if k not in SC: raise ValueError("unknown overall_pref value %r -- paste the printed value counts to Claude" % s)
    return SC[k]
rows, keep = [], []
for i, r in enumerate(ds):
    ns = [sc(a["overall_pref"]) for a in r["normal_worker_annotations"]]; es = [sc(a["overall_pref"]) for a in r["expert_worker_annotations"]]
    if len(ns) != 2 or len(es) != 2: continue
    rows.append(dict(comparison_id=r["comparison_id"], prompt_id=r["prompt_id"], source=r["source"], n1=ns[0], n2=ns[1], e1=es[0], e2=es[1])); keep.append(i)
print("kept pairs with exactly 2 normal + 2 expert annotations:", len(rows), "of", len(ds))
pd.DataFrame(rows).to_csv("mp_pairs.csv", index=False)

tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"; tok.truncation_side = "left"
lm = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
for p in lm.parameters(): p.requires_grad_(False)
L = lm.config.num_hidden_layers; MID = int(round(0.66 * L))
def fmt(prompt, comp): return tok.apply_chat_template([{"role": "user", "content": prompt}, {"role": "assistant", "content": comp}], tokenize=False)
@torch.inference_mode()
def embed(texts):
    order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), 2 * lm.config.hidden_size), dtype=np.float16)
    for b in range(0, len(texts), BS):
        idx = order[b:b + BS]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to("cuda")
        hs = lm(**enc, output_hidden_states=True).hidden_states
        out[idx] = torch.cat([hs[MID][:, -1, :], hs[-1][:, -1, :]], dim=1).float().cpu().numpy().astype(np.float16)
        if (b // BS) % 100 == 0: print("  embedded", b, "/", len(texts), flush=True)
    return out
A = [fmt(ds[i]["text"], ds[i]["completion_a"]) for i in keep]; B = [fmt(ds[i]["text"], ds[i]["completion_b"]) for i in keep]
print("embedding A ..."); EA = embed(A); print("embedding B ..."); EB = embed(B)
np.savez_compressed("mp_emb.npz", EA=EA, EB=EB); print("wrote mp_pairs.csv and mp_emb.npz", EA.shape)

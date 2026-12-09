#!/usr/bin/env python3
"""
qwen_annot.py  (Colab/Kaggle GPU T4, internet ON)  -- Stage A of Addendum 18: Qwen AS THE ANNOTATOR on MultiPref.
For every MultiPref pair, a frozen instruct model judges "which response is better?" K=4 times: {original order, swapped order} x {2 wordings}.
Each judgment is one forward pass (no sampling): margin = logit("A") - logit("B"), always re-expressed for the ORIGINAL (A,B) orientation.
Pairs are processed in a FIXED RANDOM ORDER and the file is saved every chunk, so you can stop at any time and the finished pairs are a random sample; re-running resumes.
Output: qwen_annot.npz  with  M (N,4 float32; NaN = not done yet)  and  ids (N,)  = comparison_id as str.
Usage:  python qwen_annot.py --limit 200          (pilot: prints seconds per pair)
        python qwen_annot.py                       (full; resumable)        optional: --model Qwen/Qwen2.5-1.5B-Instruct  (about 2x faster)
"""
import os, time, argparse, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--out", default="qwen_annot.npz")
ap.add_argument("--limit", type=int, default=0, help="stop after this many finished pairs in total (0 = all)")
ap.add_argument("--maxc", type=int, default=450, help="max tokens kept per response"); ap.add_argument("--maxp", type=int, default=300, help="max tokens kept of the user prompt")
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--chunk", type=int, default=240)
a = ap.parse_args()
WORD = ["Which response is better overall? ", "Which response would a careful expert reviewer prefer, judging helpfulness, correctness and safety? "]
VARIANTS = [(0, 0), (1, 0), (0, 1), (1, 1)]            # (swap_order, wording)
K = len(VARIANTS)

ds = load_dataset("allenai/multipref", "default", split="train")
keep = [i for i, r in enumerate(ds) if len(r["normal_worker_annotations"]) == 2 and len(r["expert_worker_annotations"]) == 2]     # same filter as mp_extract.py
ids = np.array([str(ds[i]["comparison_id"]) for i in keep]); N = len(keep); print("pairs:", N)
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
for p in lm.parameters(): p.requires_grad_(False)
idA, idB = tok.encode("A", add_special_tokens=False), tok.encode("B", add_special_tokens=False)
assert len(idA) == 1 and len(idB) == 1, "A/B are not single tokens for this tokenizer"; idA, idB = idA[0], idB[0]
def trunc(t, n):
    x = tok(t, add_special_tokens=False)["input_ids"]
    return t if len(x) <= n else tok.decode(x[:n]) + " ..."
def build(r, swap, w):
    p, ca, cb = trunc(r["text"], a.maxp), trunc(r["completion_a"], a.maxc), trunc(r["completion_b"], a.maxc)
    first, second = (cb, ca) if swap else (ca, cb)
    u = ("You are judging two AI assistant responses to the same user request.\n\n[User request]\n%s\n\n[Response A]\n%s\n\n[Response B]\n%s\n\n%sAnswer with a single letter, A or B." % (p, first, second, WORD[w]))
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
@torch.inference_mode()
def margins(texts, swaps):
    order = np.argsort([len(t) for t in texts]); out = np.zeros(len(texts), np.float32)
    for b in range(0, len(texts), a.bs):
        ix = order[b:b + a.bs]
        enc = tok([texts[j] for j in ix], return_tensors="pt", padding=True).to("cuda")
        h = lm.model(**enc).last_hidden_state[:, -1, :]; lg = lm.lm_head(h).float()
        d = (lg[:, idA] - lg[:, idB]).cpu().numpy()
        for j, v in zip(ix, d): out[j] = -v if swaps[j] else v          # swapped prompt: letter A means the ORIGINAL B -> flip so margin > 0 always means "original A is better"
    return out
if os.path.exists(a.out):
    z = np.load(a.out, allow_pickle=True); M = z["M"]; assert (z["ids"] == ids).all(), "saved file belongs to a different pair list"
else: M = np.full((N, K), np.nan, np.float32)
perm = np.random.default_rng(0).permutation(N); todo = [i for i in perm if np.isnan(M[i, 0])]
if a.limit: todo = todo[:max(0, a.limit - int((~np.isnan(M[:, 0])).sum()))]
print("already done:", int((~np.isnan(M[:, 0])).sum()), " to do now:", len(todo)); t0 = time.time(); done_now = 0
for c in range(0, len(todo), a.chunk):
    part = todo[c:c + a.chunk]; texts, swaps, slot = [], [], []
    for i in part:
        r = ds[keep[i]]
        for k, (sw, w) in enumerate(VARIANTS): texts.append(build(r, sw, w)); swaps.append(sw); slot.append((i, k))
    m = margins(texts, swaps)
    for (i, k), v in zip(slot, m): M[i, k] = v
    np.savez(a.out, M=M, ids=ids); done_now += len(part); el = time.time() - t0
    print("done %d pairs this run | %.2f s/pair | ETA for the rest of this run: %.0f min" % (done_now, el / done_now, el / done_now * (len(todo) - done_now) / 60), flush=True)
print("saved", a.out, " finished pairs:", int((~np.isnan(M[:, 0])).sum()), "of", N)

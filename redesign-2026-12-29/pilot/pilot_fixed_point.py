"""Proof-of-mechanism pilot: fixed-point (coordinate-ascent) lookback repair.
Model: distilgpt2 (CPU). Task: two-digit addition completions, fixed-length draft.
Compares greedy draft vs coordinate-ascent repair vs beam-4: joint logP of the
completion, exact-answer accuracy, flip fix/break counts. Real numbers only.
"""
import os, sys, json, re, random, time
sys.path.insert(0, os.path.expanduser("~/workspace/.pilot-libs"))
os.environ.setdefault("HF_HOME", os.path.expanduser("~/workspace/.hf-cache"))
os.environ.setdefault("TMPDIR", os.path.expanduser("~/workspace/.tmp"))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
random.seed(0)

tok = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
T = 8          # draft length (fixed)
K = 5          # candidate set size from draft logits
SWEEPS = 2

@torch.no_grad()
def logits_for(ids):  # ids: list[int] -> logits at each position (predicting next)
    x = torch.tensor([ids])
    return model(x).logits[0]

@torch.no_grad()
def joint_logp(prompt, comp):
    ids = prompt + comp
    lp = torch.log_softmax(logits_for(ids), -1)
    return sum(lp[len(prompt)+i-1, comp[i]].item() for i in range(len(comp)))


@torch.no_grad()
def joint_logp_batch(prompt, comps):
    x = torch.tensor([prompt + c for c in comps])
    lp = torch.log_softmax(model(x).logits, -1)
    P = len(prompt)
    return [sum(lp[b, P+i-1, comps[b][i]].item() for i in range(len(comps[b])))
            for b in range(len(comps))]

@torch.no_grad()
def greedy(prompt):
    ids = list(prompt); comp = []; cand = []
    for _ in range(T):
        lg = logits_for(ids)[-1]
        cand.append(torch.topk(lg, K).indices.tolist())
        nxt = int(torch.argmax(lg)); comp.append(nxt); ids.append(nxt)
    return comp, cand

@torch.no_grad()
def beam(prompt, width=4):
    beams = [(0.0, [])]
    for _ in range(T):
        nxt_beams = []
        for score, comp in beams:
            lg = torch.log_softmax(logits_for(prompt+comp)[-1], -1)
            top = torch.topk(lg, width)
            for v, i in zip(top.values.tolist(), top.indices.tolist()):
                nxt_beams.append((score+v, comp+[i]))
        beams = sorted(nxt_beams, key=lambda b: -b[0])[:width]
    return beams[0][1]

def repair(prompt, comp, cand):
    comp = list(comp); flips = 0
    for _ in range(SWEEPS):
        changed = False
        for t in range(T-1, -1, -1):
            trials = [comp[:t] + [c] + comp[t+1:] for c in cand[t]]
            if comp[t] not in cand[t]: trials.append(list(comp))
            scores = joint_logp_batch(prompt, trials)
            bi = max(range(len(trials)), key=lambda i: scores[i])
            best = trials[bi][t]
            if best != comp[t]:
                comp[t] = best; flips += 1; changed = True
        if not changed: break
    return comp, flips

def answer_ok(text, ans):
    nums = re.findall(r"\d+", text)
    return bool(nums) and int(nums[0]) == ans

rows = []
t0 = time.time()
for n in range(40):
    a, b = random.randint(11, 89), random.randint(11, 89)
    prompt = tok.encode(f"Question: What is {a} + {b}?\nAnswer:")
    g, cand = greedy(prompt)
    r, flips = repair(prompt, g, cand)
    bm = beam(prompt)
    rows.append(dict(a=a, b=b, ans=a+b,
        greedy_text=tok.decode(g), repair_text=tok.decode(r), beam_text=tok.decode(bm),
        greedy_ok=answer_ok(tok.decode(g), a+b), repair_ok=answer_ok(tok.decode(r), a+b),
        beam_ok=answer_ok(tok.decode(bm), a+b),
        greedy_logp=joint_logp(prompt, g), repair_logp=joint_logp(prompt, r),
        beam_logp=joint_logp(prompt, bm), flips=flips))
    print(n, rows[-1]["greedy_ok"], rows[-1]["repair_ok"], rows[-1]["beam_ok"],
          round(rows[-1]["repair_logp"]-rows[-1]["greedy_logp"],3), flips, flush=True)

def acc(k): return sum(r[k] for r in rows)/len(rows)
summary = dict(n=len(rows), model="distilgpt2", T=T, K=K, sweeps=SWEEPS,
    greedy_acc=acc("greedy_ok"), repair_acc=acc("repair_ok"), beam_acc=acc("beam_ok"),
    mean_dlogp_repair_minus_greedy=sum(r["repair_logp"]-r["greedy_logp"] for r in rows)/len(rows),
    mean_dlogp_beam_minus_greedy=sum(r["beam_logp"]-r["greedy_logp"] for r in rows)/len(rows),
    repair_beats_beam_logp=sum(r["repair_logp"]>r["beam_logp"]+1e-9 for r in rows),
    total_flips=sum(r["flips"] for r in rows),
    fix=sum((not r["greedy_ok"]) and r["repair_ok"] for r in rows),
    brk=sum(r["greedy_ok"] and (not r["repair_ok"]) for r in rows),
    seconds=round(time.time()-t0,1))
print(json.dumps(summary, indent=2))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilot-results.json")
json.dump(dict(summary=summary, rows=rows), open(out, "w"), indent=2)
print("wrote", out)

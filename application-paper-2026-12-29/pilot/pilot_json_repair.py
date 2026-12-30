"""Application pilot: exact lookback repair on structured-output (JSON) generation.

Task: messy CRM-style record -> strict JSON with type/format normalization
(YYYY-MM-DD date, plan code with underscores, seats word->int,
balance $-string->number, active yes/no->bool). 1-shot prompt, greedy draft
until '}' (max 64 tokens), then:
  - greedy draft
  - beam-4, fixed length = greedy draft length (same joint-logP objective)
  - lookback repair: ONE reverse coordinate-ascent sweep over draft positions;
    candidate set = top-5 tokens from the draft logits at each position;
    a flip is kept iff it strictly raises the exact joint logP of the whole
    completion (suffix re-scored exactly, prefix KV cache reused).
Model: HuggingFaceTB/SmolLM2-135M-Instruct (CPU). Chosen after calibration:
distilgpt2 few-shot JSON validity was at ceiling (12/12) with content copied
from the exemplar (0/12 exact); SmolLM2-135M on plain extraction was 12/12
valid and exact; on this normalization task (1-shot, 5 fields) greedy was
10/12 schema-valid, 6/12 exact (calibration set, disjoint from test records).
Metrics: JSON parse rate, schema-valid rate (exact keys + types), exact-match,
per-field accuracy, joint logP, flips (structural vs content), fix/break,
wall-clock and forward-pass rows per method. Real numbers only.
"""
import os, sys, json, re, random, time, copy
sys.path.insert(0, os.path.expanduser("~/workspace/.pilot-libs"))
os.environ.setdefault("HF_HOME", os.path.expanduser("~/workspace/.hf-cache"))
os.environ.setdefault("TMPDIR", os.path.expanduser("~/workspace/.tmp"))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(2)  # 4 threads thrashed on this 1.5-CPU box (greedy 8.7s vs 2.6s/ex)
random.seed(0)

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
K = 5            # candidate set size from draft logits
BEAM = 4
MAX_TOK = 64

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).eval()

FEW = """Convert each record to JSON. Dates as YYYY-MM-DD, plan as a lowercase code with underscores, seats as a number, balance as a number without $ or commas.
Record: Joined March 5, 2026; plan: Pro Monthly; seats: twelve; balance: $1,240.50; active: yes
JSON: {"joined": "2026-03-05", "plan": "pro_monthly", "seats": 12, "balance": 1240.50, "active": true}
"""

FIRST = ["Tom", "Anna", "David", "Sara", "Peter", "Emma", "Lucas", "Nina", "Omar",
         "Lena", "Marco", "Yuki", "Ivan", "Rosa", "Ken", "Maya", "Hugo", "Ines",
         "Paul", "Tara", "Victor", "Wendy", "Yusuf", "Zoe", "Adam", "Beth",
         "Carlos", "Dana", "Eric", "Fiona", "George", "Hana", "Igor", "Julia",
         "Kevin", "Laura", "Miguel", "Nadia", "Oscar", "Paula"]
LAST = ["Becker", "Smith", "Kim", "Jones", "Brown", "Wilson", "Meyer", "Petrova",
        "Haddad", "Fischer", "Ruiz", "Tanaka", "Novak", "Garcia", "Wong", "Patel",
        "Silva", "Costa", "Weber", "Ali", "Rossi", "Dubois", "Khan", "Larsen",
        "Murphy", "Chen", "Lopez", "Ahmed", "Frost", "Gomez", "Haugen", "Ito",
        "Jansen", "Kaur", "Lund", "Moreau", "Nagy", "Ortiz", "Park", "Quinn"]
DOMAINS = ["Example.COM", "Mail.org", "Work.NET", "example.com", "MAIL.ORG", "work.net"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
PLANS = ["Pro Monthly", "Pro Yearly", "Basic Monthly", "Basic Yearly",
         "Team Monthly", "Team Yearly"]
SEAT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
              8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
              15: "fifteen", 18: "eighteen", 20: "twenty"}

def make_record(rng):
    month = rng.randrange(12); day = rng.randint(1, 28); year = rng.choice([2024, 2025, 2026])
    plan = rng.choice(PLANS); seats = rng.choice(list(SEAT_WORDS))
    balance = round(rng.uniform(50, 9999), 2); active = rng.random() < 0.6
    text = (f"Joined {MONTHS[month]} {day}, {year}; plan: {plan}; "
            f"seats: {SEAT_WORDS[seats]}; balance: ${balance:,.2f}; "
            f"active: {'yes' if active else 'no'}")
    exp = {"joined": f"{year:04d}-{month+1:02d}-{day:02d}",
           "plan": plan.lower().replace(" ", "_"),
           "seats": seats, "balance": balance, "active": active}
    return text, exp

rng = random.Random(12345)
records = [make_record(rng) for _ in range(N)]

@torch.no_grad()
def prompt_forward(prompt_ids):
    out = model(torch.tensor([prompt_ids]), use_cache=True)
    return out.logits[0, -1], out.past_key_values  # logits predicting comp[0], prompt KV

@torch.no_grad()
def greedy(prompt_ids, first_logits, prompt_cache):
    """Returns comp, cand (top-K per position), joint logP, fwd rows."""
    comp, cand, logp = [], [], 0.0
    cache = copy.deepcopy(prompt_cache)
    lg = first_logits
    rows = 0
    for _ in range(MAX_TOK):
        lp = torch.log_softmax(lg, -1)
        cand.append(torch.topk(lp, K).indices.tolist())
        nxt = int(torch.argmax(lp)); comp.append(nxt); logp += lp[nxt].item()
        if "}" in tok.decode(comp):
            break
        out = model(torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
        cache = out.past_key_values; lg = out.logits[0, -1]; rows += 1
    return comp, cand, logp, rows

@torch.no_grad()
def beam(prompt_ids, first_logits, prompt_cache, T, width=BEAM):
    """Beam search, fixed length T, KV-cached batched steps."""
    lp = torch.log_softmax(first_logits, -1)
    top = torch.topk(lp, width)
    beams = [(v, [i]) for v, i in zip(top.values.tolist(), top.indices.tolist())]
    cache = copy.deepcopy(prompt_cache)
    cache.batch_repeat_interleave(width)
    rows = 0
    for step in range(1, T):
        x = torch.tensor([[c[-1]] for _, c in beams])
        out = model(x, past_key_values=cache, use_cache=True)
        cache = out.past_key_values; rows += len(beams)
        lp = torch.log_softmax(out.logits[:, -1], -1)
        cand_beams = []
        for bi, (score, comp) in enumerate(beams):
            top = torch.topk(lp[bi], width)
            for v, i in zip(top.values.tolist(), top.indices.tolist()):
                cand_beams.append((score + v, comp + [i], bi))
        cand_beams = sorted(cand_beams, key=lambda b: -b[0])[:width]
        beams = [(sc, c) for sc, c, _ in cand_beams]
        cache.reorder_cache(torch.tensor([bi for _, _, bi in cand_beams]))
    comp = beams[0][1]
    return comp, joint_logp_full(prompt_ids, comp), rows + 1

@torch.no_grad()
def joint_logp_full(prompt_ids, comp):
    P = len(prompt_ids)
    o = model(torch.tensor([prompt_ids + comp]), use_cache=False)
    lp = torch.log_softmax(o.logits[0], -1)
    return sum(lp[P + i - 1, comp[i]].item() for i in range(len(comp)))

@torch.no_grad()
def repair(prompt_ids, comp, cand):
    """One reverse coordinate-ascent sweep. Exact joint-logP trial scores:
    prefix (prompt+comp[:t]) is the original draft prefix (reverse order =>
    untouched so far), so its KV cache is cropped from one full forward and
    the candidate's local logP is read off that forward's logits; the suffix
    comp[t:] is re-scored in one batched forward per position."""
    P, T = len(prompt_ids), len(comp)
    rows_comp0 = list(comp)
    comp = list(comp)
    out = model(torch.tensor([prompt_ids + comp]), use_cache=True)
    full_cache, full_logits = out.past_key_values, out.logits[0]
    rows = 1
    flips = []
    for t in range(T - 1, -1, -1):
        trials = cand[t] if comp[t] in cand[t] else cand[t] + [comp[t]]
        lp_prefix = torch.log_softmax(full_logits[P + t - 1], -1)
        suffixes = [[c] + comp[t + 1:] for c in trials]
        cache = copy.deepcopy(full_cache)
        cache.crop(-(T - t))                   # keep prompt + comp[:t]
        cache.batch_repeat_interleave(len(trials))
        o = model(torch.tensor(suffixes), past_key_values=cache, use_cache=False)
        rows += len(trials)
        lp_suf = torch.log_softmax(o.logits, -1)  # [trial, suffix_pos, vocab]
        scores = []
        for bi, c in enumerate(trials):
            s = lp_prefix[c].item()
            for i in range(t + 1, T):
                s += lp_suf[bi, i - t - 1, comp[i]].item()
            scores.append(s)
        bi = max(range(len(trials)), key=lambda i: scores[i])
        if trials[bi] != comp[t]:
            flips.append({"pos": t, "from": tok.decode([comp[t]]),
                          "to": tok.decode([trials[bi]]),
                          "dlogp_suffix": scores[bi] - scores[trials.index(comp[t])]})
            comp[t] = trials[bi]
    # exact joint logP of draft and repaired completion (full forwards,
    # same accounting as beam; avoids cache-vs-full numeric drift)
    draft_logp = joint_logp_full(prompt_ids, list(rows_comp0))
    logp = joint_logp_full(prompt_ids, comp)
    return comp, flips, logp, draft_logp, rows + 2

def evaluate(text, exp):
    m = re.search(r"\{.*\}", text, re.S)
    res = {"parse": False, "schema": False, "exact": False, "fields": 0}
    if not m:
        return res
    try:
        d = json.loads(m.group(0))
    except Exception:
        return res
    res["parse"] = True
    if isinstance(d, dict):
        res["fields"] = sum(d.get(k) == v for k, v in exp.items())
        res["schema"] = (set(d) == set(exp)
                         and isinstance(d.get("joined"), str)
                         and isinstance(d.get("plan"), str)
                         and isinstance(d.get("seats"), int)
                         and not isinstance(d.get("seats"), bool)
                         and isinstance(d.get("balance"), (int, float))
                         and not isinstance(d.get("balance"), bool)
                         and isinstance(d.get("active"), bool))
        res["exact"] = (d == exp)
    return res

STRUCT = set('{}[]":,')
def flip_type(f):
    s = f["from"] + f["to"]
    return "structural" if any(ch in STRUCT for ch in s) else "content"

rows = []
t_start = time.time()
for n, (text, exp) in enumerate(records):
    prompt_ids = tok.encode(FEW + f"Record: {text}\nJSON:")
    t0 = time.time()
    first_logits, prompt_cache = prompt_forward(prompt_ids)
    g, cand, g_logp, g_rows = greedy(prompt_ids, first_logits, prompt_cache)
    t_greedy = time.time() - t0
    t0 = time.time()
    bm, bm_logp, bm_rows = beam(prompt_ids, first_logits, prompt_cache, len(g))
    t_beam = time.time() - t0
    t0 = time.time()
    r, flips, r_logp, g_logp, r_rows = repair(prompt_ids, g, cand)
    t_repair = time.time() - t0
    ev = {k: evaluate(tok.decode(c), exp) for k, c in
          [("greedy", g), ("beam", bm), ("repair", r)]}
    rows.append(dict(
        record=text, expected=exp, T=len(g),
        greedy_text=tok.decode(g), beam_text=tok.decode(bm), repair_text=tok.decode(r),
        greedy=ev["greedy"], beam=ev["beam"], repair=ev["repair"],
        greedy_logp=g_logp, beam_logp=bm_logp, repair_logp=r_logp,
        flips=flips,
        sec={"greedy_incl_prompt": round(t_greedy, 2), "beam": round(t_beam, 2),
             "repair": round(t_repair, 2)},
        fwd_rows={"greedy": g_rows + 1, "beam": bm_rows, "repair": r_rows}))
    print(n, "T", len(g), "g", ev["greedy"], "r", ev["repair"], "b", ev["beam"],
          "flips", len(flips), "dlogp_r", round(r_logp - g_logp, 3),
          "dlogp_b", round(bm_logp - g_logp, 3),
          "sec", rows[-1]["sec"], flush=True)

def rate(method, key):
    return sum(r[method][key] for r in rows) / len(rows)
summary = dict(
    n=len(rows), model=MODEL, K=K, sweeps=1, beam_width=BEAM,
    mean_T=sum(r["T"] for r in rows) / len(rows),
    parse_rate={m: rate(m, "parse") for m in ["greedy", "repair", "beam"]},
    schema_valid_rate={m: rate(m, "schema") for m in ["greedy", "repair", "beam"]},
    exact_rate={m: rate(m, "exact") for m in ["greedy", "repair", "beam"]},
    mean_fields_correct_of_5={m: sum(r[m]["fields"] for r in rows) / len(rows)
                              for m in ["greedy", "repair", "beam"]},
    mean_dlogp_repair_minus_greedy=sum(r["repair_logp"] - r["greedy_logp"] for r in rows) / len(rows),
    mean_dlogp_beam_minus_greedy=sum(r["beam_logp"] - r["greedy_logp"] for r in rows) / len(rows),
    repair_beats_beam_logp=sum(r["repair_logp"] > r["beam_logp"] + 1e-9 for r in rows),
    total_flips=sum(len(r["flips"]) for r in rows),
    flips_structural=sum(flip_type(f) == "structural" for r in rows for f in r["flips"]),
    flips_content=sum(flip_type(f) == "content" for r in rows for f in r["flips"]),
    records_with_flips=sum(bool(r["flips"]) for r in rows),
    repair_fix_schema=sum((not r["greedy"]["schema"]) and r["repair"]["schema"] for r in rows),
    repair_break_schema=sum(r["greedy"]["schema"] and (not r["repair"]["schema"]) for r in rows),
    repair_fix_exact=sum((not r["greedy"]["exact"]) and r["repair"]["exact"] for r in rows),
    repair_break_exact=sum(r["greedy"]["exact"] and (not r["repair"]["exact"]) for r in rows),
    beam_fix_schema=sum((not r["greedy"]["schema"]) and r["beam"]["schema"] for r in rows),
    beam_break_schema=sum(r["greedy"]["schema"] and (not r["beam"]["schema"]) for r in rows),
    mean_sec={m: sum(r["sec"][k] for r in rows) / len(rows) for m, k in
              [("greedy_incl_prompt", "greedy_incl_prompt"), ("beam", "beam"), ("repair", "repair")]},
    mean_fwd_rows={m: sum(r["fwd_rows"][m] for r in rows) / len(rows)
                   for m in ["greedy", "beam", "repair"]},
    total_seconds=round(time.time() - t_start, 1))
print(json.dumps(summary, indent=2))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilot-results.json")
json.dump(dict(summary=summary, rows=rows), open(out, "w"), indent=2)
print("wrote", out)

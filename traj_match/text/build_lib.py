"""Build a template library (one JSON schema for every rule source).

    python build_lib.py hand  <ds> rules_hand.txt     -> libs/<ds>_hand.json      (RuleInsert-hand)
    python build_lib.py mine  <ds>                    -> libs/<ds>_mined.json     (CompoInsert, discovered)
    python build_lib.py rules <ds> <file> <name>      -> libs/<ds>_<name>.json    (RuleInsert-LLM, same path as hand)

Mining (fixed before any text number existed, logged in baseline_decisions.md §7c):
  * contiguous n-grams, n = 2..4, and single-token-piece frames a … b with a hole of 1..MAX_HOLE tokens;
  * score = count x (ntok - 1) = actions saved, the compression criterion (the text image of the molecule `freq`);
  * frames must clear PMI >= 1 nat against the unigram-independence expectation, or `the … the` would win on
    commonness alone;
  * min count 20, capacity 256 (the molecule library capacity), ranked jointly.
Hand/LLM rules: each rule expands into its GPT-2 tokenisations (leading space or not, capitalised); a variant is
kept iff it occurs >= 20 times in the mining sample, and its count becomes its weight. The SAME occurrence code as
training (space.occurrences) does the counting, so a kept rule is guaranteed to be matchable.
"""
import json, os, sys, math
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from space import Template, occurrences

T = "/shared_data0/edonson/traj_match/text"
MAX_HOLE, CAP, MIN_COUNT, N_MINE, PMI_MIN = 16, 256, 20, 300_000, 1.0
tk = Tokenizer.from_file(f"{T}/models/gpt2/tokenizer.json")
V = tk.get_vocab_size()


def load(ds, split, n=None):
    z = np.load(f"{T}/data/{ds}/{split}.npz")
    tok, off = z["tok"], z["off"]
    m = len(off) - 1 if n is None else min(n, len(off) - 1)
    return tok[:off[m]], off[:m + 1]


def sentences(tok, off):
    return [tok[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]


# ------------------------------------------------------------------ mining
def mine(ds):
    tok, off = load(ds, "train", N_MINE)
    tok = tok.astype(np.int64)
    sid = np.repeat(np.arange(len(off) - 1), np.diff(off))
    N = len(tok)
    uni = np.bincount(tok, minlength=V).astype(np.float64); p = uni / uni.sum()
    cand = []
    for n in (2, 3, 4):                                          # contiguous n-grams
        if N < n:
            continue
        ok = sid[:N - n + 1] == sid[n - 1:]
        key = np.zeros(N - n + 1, np.int64)
        for j in range(n):
            key = key * 65536 + tok[j:N - n + 1 + j]
        u, c = np.unique(key[ok], return_counts=True)
        sel = c >= MIN_COUNT
        for k, cc in zip(u[sel], c[sel]):
            ids = []
            for _ in range(n):
                ids.append(int(k % 65536)); k //= 65536
            cand.append({"pieces": [ids[::-1]], "count": int(cc), "score": int(cc) * (n - 1), "kind": "phrase"})
    keys, npairs = [], 0                                         # single-token frames a … b
    for d in range(1, MAX_HOLE + 1):
        L = N - d - 1
        if L <= 0:
            break
        ok = sid[:L] == sid[d + 1:]
        keys.append(tok[:L][ok] * 65536 + tok[d + 1:][ok]); npairs += int(ok.sum())
    u, c = np.unique(np.concatenate(keys), return_counts=True)
    a, b = u // 65536, u % 65536
    exp = npairs * p[a] * p[b]
    pmi = np.log(c / np.maximum(exp, 1e-12))
    sel = (c >= MIN_COUNT) & (pmi >= PMI_MIN)
    n_fr_raw = int((c >= MIN_COUNT).sum())
    for aa, bb, cc, pm in zip(a[sel], b[sel], c[sel], pmi[sel]):
        cand.append({"pieces": [[int(aa)], [int(bb)]], "count": int(cc), "score": int(cc), "kind": "frame",
                     "pmi": float(pm)})
    cand.sort(key=lambda r: -r["score"])
    lib = cand[:CAP]
    meta = {"source": "mined", "n_sentences": len(off) - 1, "candidates": len(cand),
            "frames_before_pmi_filter": n_fr_raw, "kept": len(lib),
            "kept_phrases": sum(r["kind"] == "phrase" for r in lib), "kept_frames": sum(r["kind"] == "frame" for r in lib)}
    return lib, meta


# ------------------------------------------------------------------ rules (hand or LLM)
def piece_variants(text, first):
    """Tokenisation variants of one piece. Punctuation spacing is tried both ways ("day ," and "day,") because LM1B
    is pre-tokenised with a space before punctuation and TinyStories is not; a rule's *spelling convention* must not
    decide whether it matches. Applied identically to hand and LLM rules (§7c)."""
    text = text.strip()
    if not text:
        return []
    import re
    forms = {text, re.sub(r"\s+([,.!?;:'\")])", r"\1", text), re.sub(r"(\w)([,.!?;:])", r"\1 \2", text)}
    out = set()
    for f in forms:
        out.update(_piece_variants_one(f.strip(), first))
    return sorted(out)


def _piece_variants_one(text, first):
    if not text:
        return []
    alpha = text[0].isalnum()
    if first:
        cap = text[0].upper() + text[1:]
        vs = {text, " " + text, cap, " " + cap} if alpha else {text, " " + text}
    else:
        vs = {" " + text} if alpha else {text, " " + text}
    return sorted(vs)


def expand_rule(line):
    parts = [x for x in line.split("…")]
    if any(not x.strip() for x in parts):
        return []
    from itertools import product
    vs = [piece_variants(x, i == 0) for i, x in enumerate(parts)]
    out = []
    for combo in product(*vs):
        pieces = [tk.encode(x).ids for x in combo]
        if all(pieces) and sum(len(x) for x in pieces) >= 2:
            out.append(pieces)
    return out


def rules(ds, path, name):
    lines = [l.rstrip("\n") for l in open(path, encoding="utf-8")]
    lines = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
    sents = sentences(*load(ds, "train", 100_000))
    inv = {}
    for i, y in enumerate(sents):
        for t in set(y):
            inv.setdefault(t, set()).add(i)
    lib, per_rule = [], []
    for line in lines:
        kept = []
        for pieces in expand_rule(line):
            t = Template(pieces)
            cand = set.intersection(*[inv.get(p[0], set()) for p in pieces])
            cnt = sum(len(occurrences(sents[i], t, MAX_HOLE)) for i in cand)
            if cnt >= MIN_COUNT:
                kept.append({"pieces": pieces, "count": cnt, "score": cnt * (t.ntok - 1),
                             "kind": "frame" if len(pieces) > 1 else "phrase", "rule": line})
        lib += kept
        per_rule.append({"rule": line, "variants_kept": len(kept), "count": sum(k["count"] for k in kept)})
    seen, uniq = set(), []
    for r in sorted(lib, key=lambda r: -r["score"]):
        k = json.dumps(r["pieces"])
        if k not in seen:
            seen.add(k); uniq.append(r)
    lib = uniq[:CAP]
    meta = {"source": name, "rules": len(lines), "rules_with_any_variant": sum(r["variants_kept"] > 0 for r in per_rule),
            "kept": len(lib), "kept_frames": sum(r["kind"] == "frame" for r in lib), "per_rule": per_rule}
    return lib, meta


def main():
    mode, ds = sys.argv[1], sys.argv[2]
    if mode == "mine":
        lib, meta = mine(ds); name = "mined"
    else:
        name = "hand" if mode == "hand" else sys.argv[4]
        lib, meta = rules(ds, sys.argv[3], name)
    for r in lib:
        r["text"] = " … ".join(tk.decode(p) for p in r["pieces"])
    os.makedirs(f"{T}/libs", exist_ok=True)
    out = f"{T}/libs/{ds}_{name}.json"
    json.dump({"meta": meta, "templates": lib}, open(out, "w"), indent=0)
    print(out, json.dumps({k: v for k, v in meta.items() if k != "per_rule"}))
    for r in lib[:25]:
        print("   %-8s %7d  %r" % (r["kind"], r["count"], r["text"]))
    if "per_rule" in meta:
        dead = [r["rule"] for r in meta["per_rule"] if r["variants_kept"] == 0]
        print("   rules that never matched:", dead)


if __name__ == "__main__":
    main()

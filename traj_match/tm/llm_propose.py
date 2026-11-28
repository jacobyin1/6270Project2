"""E2 / Idea 1 (proposal §4.3): LLM-proposed action vocabularies, with feedback-based refinement.

Scope, stated plainly because it is a deviation from §4.3 as written
--------------------------------------------------------------------
§4.3 has the policy emit a full executable specification y = (A_y, T_y, dec_y): action templates, their
deterministic effects, and a decomposition routine. We instead have the policy emit **only the action
vocabulary** -- a list of composite templates in the declarative language CompoGrow already uses -- and run
it inside the verified CompoGrow executor, which supplies T_y and dec_y.

Two reasons:
  1. It isolates the quantity §2 says is the contribution ("learning which action to execute from learning
     which action templates should be available"). The executor is held fixed across every proposal, so a
     reward difference is attributable to the vocabulary and not to a model that happened to write a better
     decomposition routine.
  2. It never executes model-generated code. Running arbitrary generated Python in a shared cluster pod is
     a risk not worth taking for an experiment whose question is about vocabularies.

The cost is that proposals cannot invent genuinely new *kinds* of transformation, only new multi-atom
attachment patterns. That ceiling must be reported with any E2/E3 result.

Admissibility (§4.3, "Each proposal is checked for executability, action legality, and successful
reconstruction of training targets"): a template is admitted only if it parses, is connected to the anchor,
respects max_size, has legal atom types and bond orders, and is *matchable* -- it occurs in at least
`min_support` of a sample of real training molecules. An unmatchable template is dead weight: it occupies a
head channel and is never applicable. A proposal with no admissible template gets the fixed low reward.

Usage (inside a pod, needs the local model on /shared_data0):
  python -I llm_propose.py --round 0 --g 16 --out <dir>
  python -I llm_propose.py --round 1 --g 16 --out <dir> --feedback <dir>/round0/scores.json
"""
import argparse, json, os, random, re, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as tmdata
from compogrow import CompoGrow, pattern_key, template_size, _canon

MODEL = "/shared_data0/edonson/models/Qwen2.5-Coder-7B-Instruct"
ATOM_SYM = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
N_ATOM, N_BOND = 9, 3

SPEC = """You are designing the action vocabulary for a generative model of molecular graphs.

The model builds a molecule by repeatedly applying actions. Two PRIMITIVE actions always exist:
  AddAtom(i, type, order): append a new atom bonded to existing atom i
  AddBond(i, j, order):    add a bond between two existing atoms (ring closure)

You propose COMPOSITE actions. One composite attaches several new atoms to a single existing "anchor" atom
in ONE step, so a molecule that needs 25 primitive actions might need only 10 with a good vocabulary. Fewer
steps means cheaper sampling, and composites whose parts always co-occur are easier for the model to predict.

A composite template is JSON:
  {"atoms": [<type>, ...], "edges": [[a, b, order], ...]}
where:
  - "atoms" lists the new atoms, as indices into this alphabet: %s
  - each edge joins two positions; -1 means the ANCHOR atom (which already exists),
    0..k-1 index "atoms"; order is 1 (single), 2 (double) or 3 (triple)
  - the pattern must be CONNECTED to the anchor, and may contain at most %d new atoms
  - rings are expressed by edges that close a cycle, e.g. a benzene ring attached by one bond

Example, attaching a 6-carbon aromatic-like ring (Kekulized, alternating orders) by a single bond:
  {"atoms": [0,0,0,0,0,0],
   "edges": [[-1,0,1],[0,1,2],[1,2,1],[2,3,2],[3,4,1],[4,5,2],[5,0,1]]}

Example, attaching a carboxyl-like group (C with =O and -O):
  {"atoms": [0,2,2], "edges": [[-1,0,1],[0,1,2],[0,2,1]]}

The data is ZINC250K: drug-like molecules, heavy on fused aromatic and heteroaromatic rings, amides, ethers,
sulfonamides and halogen substituents. Propose templates that occur OFTEN in such molecules. A template that
never occurs is worse than useless: it wastes a model output channel and is never applicable.

Return ONLY a JSON array of %d templates, no prose, no markdown fence."""

REFINE = """
Your previous proposals were evaluated. Admitted templates were matched against real molecules and the
vocabulary was scored by training a small model on it; higher reward is better.

%s

Use this feedback. Keep what scored well, drop templates that were rejected or never matched, and propose
patterns that are common in drug-like molecules. Return ONLY a JSON array of %d templates."""


# ---------------------------------------------------------------- validation
def validate_template(t, max_size):
    """Return (key, None) if admissible as a well-formed template, else (None, reason)."""
    if not isinstance(t, dict):
        return None, "not an object"
    atoms, edges = t.get("atoms"), t.get("edges")
    if not isinstance(atoms, list) or not isinstance(edges, list):
        return None, "missing atoms/edges"
    k = len(atoms)
    if k < 2:
        return None, "fewer than 2 atoms (that is a primitive, already available)"
    if k > max_size:
        return None, f"{k} atoms exceeds max_size {max_size}"
    if not all(isinstance(x, int) and 0 <= x < N_ATOM for x in atoms):
        return None, "atom type out of range"
    clean = []
    for e in edges:
        if not (isinstance(e, list) and len(e) == 3):
            return None, "edge is not [a, b, order]"
        a, b, o = e
        if not all(isinstance(x, int) for x in (a, b, o)):
            return None, "edge entries must be integers"
        if not (1 <= o <= N_BOND):
            return None, f"bond order {o} not in 1..{N_BOND}"
        if a == b or not (-1 <= a < k) or not (-1 <= b < k):
            return None, "edge endpoint out of range"
        if a > b:
            a, b = b, a
        clean.append((a, b, o))
    if not any(a == -1 for a, b, o in clean):
        return None, "not attached to the anchor (-1)"
    # connectivity of {anchor} U atoms
    adj = {i: set() for i in range(-1, k)}
    for a, b, o in clean:
        adj[a].add(b)
        adj[b].add(a)
    seen, stack = {-1}, [-1]
    while stack:
        for y in adj[stack.pop()]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    if len(seen) != k + 1:
        return None, "pattern is disconnected from the anchor"
    return _canon(tuple(atoms), tuple(sorted(set(clean)))), None


def support(keys, graphs, rng, n_mol=300, max_size=4):
    """How often each template actually occurs as an attachment pattern in real molecules."""
    from actions import adj_list, bfs_tree
    from compogrow import _subtrees
    want = set(keys)
    hits = Counter()
    for _ in range(n_mol):
        atom, bond = graphs[rng.randrange(len(graphs))]
        n = len(atom)
        root = rng.randrange(n)
        parent, order = bfs_tree(adj_list(bond), root, rng)
        if len(order) != n:
            continue
        tree_children = {}
        for v in order[1:]:
            tree_children.setdefault(parent[v], []).append(v)
        found = set()
        for u in order:
            for s in _subtrees(u, tree_children, set(), max_size):
                if len(s) < 2:
                    continue
                k = pattern_key(atom, bond, u, s)
                if k in want:
                    found.add(k)
        for k in found:
            hits[k] += 1
    return {k: hits[k] / n_mol for k in keys}


# ---------------------------------------------------------------- generation
def generate(prompt, g, seed, max_new=1400):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    outs = []
    torch.manual_seed(seed)
    enc = tok([text], return_tensors="pt").to("cuda")
    for _ in range(g):
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.9, top_p=0.95,
                               pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs


def parse_array(txt):
    """Pull the first JSON array out of a completion, tolerating markdown fences and trailing prose."""
    txt = re.sub(r"^\s*```(?:json)?|```\s*$", "", txt.strip(), flags=re.M)
    i = txt.find("[")
    if i < 0:
        return None, "no JSON array found"
    depth = 0
    for j in range(i, len(txt)):
        if txt[j] == "[":
            depth += 1
        elif txt[j] == "]":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(txt[i:j + 1]), None
                except Exception as e:
                    return None, f"JSON parse error: {e}"
    return None, "unterminated JSON array"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--subset", type=int, default=50000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--g", type=int, default=16, help="proposals sampled per round (G in GRPO terms)")
    ap.add_argument("--n_templates", type=int, default=24, help="templates requested per proposal")
    ap.add_argument("--max_size", type=int, default=4)
    ap.add_argument("--min_support", type=float, default=0.01,
                    help="a template must occur in at least this fraction of sampled molecules")
    ap.add_argument("--feedback", default=None, help="scores.json from the previous round")
    ap.add_argument("--allow_incomplete", action="store_true",
                    help="refine on a round whose proxy runs have not all finished (not for reported results)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rd = os.path.join(a.out, f"round{a.round}")
    os.makedirs(rd, exist_ok=True)
    rng = random.Random(a.seed + a.round)

    sub = tmdata.make_subset(a.data, a.subset, 0)
    graphs = tmdata.load_graphs(a.data, sub["train_rows"],
                                cache=os.path.join(a.data, f"graphs_N{a.subset}_seed0.npz"))

    prompt = SPEC % (", ".join(f"{i}={s}" for i, s in enumerate(ATOM_SYM)), a.max_size, a.n_templates)
    if a.feedback:
        fb = json.load(open(a.feedback))
        # A proposal whose proxy run has not finished carries R_FAIL only as a placeholder. Showing it to
        # the policy as a rejection would teach the opposite of what the round measured, so an incomplete
        # round is refused outright rather than silently filtered.
        stale = [q["id"] for q in fb if q.get("pending")]
        if stale and not a.allow_incomplete:
            sys.exit(f"{a.feedback} still has unscored proposals {stale}; finish `e2_llm.sh score` first "
                     f"(or pass --allow_incomplete to deliberately refine on a partial round)")
        fb = [q for q in fb if not q.get("pending")]
        lines = []
        for p in sorted(fb, key=lambda x: -x.get("reward", -1e9))[:6]:
            lines.append(f"- proposal {p['id']}: reward {p.get('reward', 'not scored')}, "
                         f"{p['n_admitted']}/{p['n_proposed']} templates admitted, "
                         f"{p['n_supported']} matched real molecules. "
                         f"rejections: {json.dumps(p['reject_counts'])}")
        prompt += REFINE % ("\n".join(lines), a.n_templates)
    open(os.path.join(rd, "prompt.txt"), "w").write(prompt)

    comps = generate(prompt, a.g, a.seed * 100 + a.round)
    results = []
    for i, txt in enumerate(comps):
        open(os.path.join(rd, f"raw{i}.txt"), "w").write(txt)
        arr, err = parse_array(txt)
        rec = {"id": i, "n_proposed": 0, "n_admitted": 0, "n_supported": 0, "reject_counts": {},
               "parse_error": err}
        if arr is None:
            results.append(rec)
            continue
        rec["n_proposed"] = len(arr)
        keys, rejects = [], Counter()
        for t in arr:
            k, why = validate_template(t, a.max_size)
            if k is None:
                rejects[why] += 1
            elif k not in keys:
                keys.append(k)
        rec["reject_counts"] = dict(rejects)
        rec["n_admitted"] = len(keys)
        if keys:
            sup = support(keys, graphs, rng, n_mol=300, max_size=a.max_size)
            keep = [k for k in keys if sup[k] >= a.min_support]
            rec["n_supported"] = len(keep)
            rec["support"] = {k: round(sup[k], 4) for k in keys}
            rec["sizes"] = dict(Counter(template_size(k) for k in keep))
            if keep:  # a proposal whose templates never occur in real molecules is inadmissible (D20):
                      # no library is written, so e2_reward sees no run and assigns R_FAIL
                lib = {"templates": keep, "weights": {k: float(sup[k]) for k in keep},
                       "source": f"llm round{a.round} proposal{i}"}
                json.dump(lib, open(os.path.join(rd, f"lib{i}.json"), "w"), indent=1)
        results.append(rec)
    json.dump(results, open(os.path.join(rd, "proposals.json"), "w"), indent=1)
    adm = [r for r in results if r["n_supported"] > 0]
    print(json.dumps({"round": a.round, "proposals": len(results), "with_admissible_templates": len(adm),
                      "mean_admitted": float(np.mean([r["n_admitted"] for r in results])),
                      "mean_supported": float(np.mean([r["n_supported"] for r in results]))}, indent=1))
    print(f"libraries written to {rd}/lib*.json")


if __name__ == "__main__":
    main()

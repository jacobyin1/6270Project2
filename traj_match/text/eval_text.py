"""Score generated sentences. GPT-2 large is the judge (the diffusion-LM generation convention, §7b).

    gen_ppl      corpus perplexity exp(sum NLL / sum tokens) under GPT-2 large, each sentence prefixed by <|endoftext|>
    entropy      mean per-sentence unigram token entropy (nats); perplexity alone rewards repetitive text
    distinct_n   unique n-grams / total n-grams over all samples, n = 1, 2, 3
    adj_repeat   fraction of adjacent token pairs that are identical ("the the"): the direct signature of two
                 uncoordinated simultaneous insertions, i.e. of the failure the efficiency hypothesis is about
    mean_len, frac_empty
Also scores the same number of real test sentences, so every number has a reference beside it.
    python eval_text.py --ds ts --runs RUN1,RUN2 [--nfe 8,16,...]
"""
import argparse, json, math, os, sys
from collections import Counter
import numpy as np
import torch
from safetensors.torch import load_file

TROOT = "/shared_data0/edonson/traj_match/text"


def judge(dev):
    from transformers import GPT2LMHeadModel, GPT2Config
    cfg = GPT2Config.from_json_file(f"{TROOT}/models/gpt2-large/config.json")
    m = GPT2LMHeadModel(cfg)
    sd = load_file(f"{TROOT}/models/gpt2-large/model.safetensors")
    # the openai-community checkpoint stores the transformer's keys without the "transformer." prefix
    missing, unexpected = m.transformer.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.endswith(("attn.bias", "attn.masked_bias"))]
    assert not bad and not [k for k in unexpected if not k.endswith(("attn.bias", "attn.masked_bias"))], (bad, unexpected)
    m.tie_weights()
    assert torch.equal(m.lm_head.weight, m.transformer.wte.weight)
    return m.to(dev).eval().half()


@torch.no_grad()
def nll(m, seqs, dev, bs=128):
    tot, n = 0.0, 0
    seqs = [s for s in seqs if len(s) > 0]
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]; L = max(len(s) for s in chunk) + 1
        x = torch.full((len(chunk), L), 50256, dtype=torch.long); mask = torch.zeros(len(chunk), L)
        for k, s in enumerate(chunk):
            x[k, 1:len(s) + 1] = torch.tensor(s); mask[k, 1:len(s) + 1] = 1
        x, mask = x.to(dev), mask.to(dev)
        lg = m(x).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1).gather(2, x[:, 1:, None]).squeeze(2)
        tot += float(-(lp * mask[:, 1:]).sum()); n += int(mask[:, 1:].sum())
    return tot, n


def metrics(m, seqs, dev):
    tot, n = nll(m, seqs, dev)
    ent = []
    for s in seqs:
        if len(s):
            c = np.array(list(Counter(s).values()), float); p = c / c.sum(); ent.append(float(-(p * np.log(p)).sum()))
    out = {"n": len(seqs), "gen_ppl": math.exp(tot / max(n, 1)), "entropy": float(np.mean(ent)) if ent else 0.0,
           "mean_len": float(np.mean([len(s) for s in seqs])), "frac_empty": float(np.mean([len(s) == 0 for s in seqs]))}
    for k in (1, 2, 3):
        grams = [tuple(s[i:i + k]) for s in seqs for i in range(len(s) - k + 1)]
        out[f"distinct_{k}"] = len(set(grams)) / max(len(grams), 1)
    pairs = sum(max(len(s) - 1, 0) for s in seqs)
    out["adj_repeat"] = sum(int(s[i] == s[i + 1]) for s in seqs for i in range(len(s) - 1)) / max(pairs, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ts")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ref_n", type=int, default=2000)
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    m = judge(dev)
    z = np.load(f"{TROOT}/data/{a.ds}/test.npz"); tok, off = z["tok"], z["off"]
    rng = np.random.RandomState(0); idx = rng.choice(len(off) - 1, a.ref_n, replace=False)
    ref = [tok[off[i]:off[i + 1]].tolist() for i in idx]
    R = {"reference_test": metrics(m, ref, dev)}
    print("reference", json.dumps(R["reference_test"]), flush=True)
    for run in a.runs.split(","):
        out = {}
        for f in sorted(os.listdir(run)):
            if f.startswith("samples_nfe") and f.endswith(".npy"):
                nfe = int(f[len("samples_nfe"):-4])
                seqs = [list(map(int, s)) for s in np.load(f"{run}/{f}", allow_pickle=True)]
                out[nfe] = metrics(m, seqs, dev)
                print(run, nfe, json.dumps(out[nfe]), flush=True)
                if a.show:
                    from tokenizers import Tokenizer
                    tk = Tokenizer.from_file(f"{TROOT}/models/gpt2/tokenizer.json")
                    for s_ in seqs[:a.show]:
                        print("      |", tk.decode(s_))
        lat = f"{run}/latency.json"
        if os.path.exists(lat):
            L = json.load(open(lat))
            for k, v in L.items():
                if k.isdigit() and int(k) in out:
                    out[int(k)].update(v)
        json.dump({"reference_test": R["reference_test"], "by_nfe": out}, open(f"{run}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()

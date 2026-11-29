"""Sentence-level datasets for the text transfer, GPT-2 BPE tokens (the tokenizer of the GPT-2-large judge).

Writes /shared_data0/edonson/traj_match/text/data/<ds>/{train,iter,test}.npz, each with
    tok  int32  all sentences concatenated
    off  int64  sentence start offsets, len = n_sentences + 1
plus stats.json. Sentences are kept iff 4 <= n_tokens <= 64 (MAX_LEN).

    ts    TinyStoriesV2-GPT4: the first 300 MB of the train file (byte-range download; the last partial story is
          dropped) split into sentences; test = the official valid file.
    lm1b  dvruette/lm1b: train shard 0 of 9 (already one sentence per line); test = the official test split.

From each train pool: `iter` = 50,000 held-out sentences for search/proxy scoring (never test), `train` = the
first 1,000,000 of the rest after a seeded shuffle. Same protocol as the molecule `iter` split.
"""
import json, os, re, sys, random
import numpy as np
from tokenizers import Tokenizer

T = "/shared_data0/edonson/traj_match/text"
MAX_LEN, MIN_LEN, N_TRAIN, N_ITER = 64, 4, None, 50_000   # N_TRAIN None = whole pool after iter (§7c)
SPLIT = re.compile(r'(?<=[.!?])\s+|(?<=[.!?]")\s+')
tk = Tokenizer.from_file(f"{T}/models/gpt2/tokenizer.json")


def ts_sentences(path, drop_last):
    text = open(path, encoding="utf-8", errors="ignore").read()
    stories = text.split("<|endoftext|>")
    if drop_last:
        stories = stories[:-1]
    for s in stories:
        s = " ".join(s.split())
        for x in SPLIT.split(s):
            x = x.strip()
            if x:
                yield x


def lm1b_sentences(path):
    import pyarrow.parquet as pq
    tab = pq.read_table(path)
    col = [c for c in tab.column_names if c in ("text", "sentence")][0]
    for x in tab.column(col).to_pylist():
        x = " ".join(x.split())
        if x:
            yield x


def encode(sents, bs=20000):
    out, buf = [], []
    for s in sents:
        buf.append(s)
        if len(buf) == bs:
            out += [e.ids for e in tk.encode_batch(buf)]; buf = []
    if buf:
        out += [e.ids for e in tk.encode_batch(buf)]
    return out


def save(path, seqs):
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    tok = np.fromiter((t for s in seqs for t in s), np.int32, count=int(off[-1]))
    np.savez(path, tok=tok, off=off)


def build(ds):
    if ds == "ts":
        pool = encode(ts_sentences(f"{T}/raw/tinystories/train_head300m.txt", True))
        test = encode(ts_sentences(f"{T}/raw/tinystories/valid.txt", False))
    else:
        pool = encode(lm1b_sentences(f"{T}/raw/lm1b/train-00000-of-00009.parquet"))
        test = encode(lm1b_sentences(f"{T}/raw/lm1b/test.parquet"))
    st = {"pool_raw": len(pool), "test_raw": len(test)}
    keep = lambda xs: [x for x in xs if MIN_LEN <= len(x) <= MAX_LEN]
    pool, test = keep(pool), keep(test)
    st.update(pool_kept=len(pool), test_kept=len(test))
    random.Random(0).shuffle(pool)
    it, tr = pool[:N_ITER], (pool[N_ITER:] if N_TRAIN is None else pool[N_ITER:N_ITER + N_TRAIN])
    d = f"{T}/data/{ds}"; os.makedirs(d, exist_ok=True)
    save(f"{d}/train.npz", tr); save(f"{d}/iter.npz", it); save(f"{d}/test.npz", test)
    L = np.array([len(x) for x in tr])
    st.update(train=len(tr), iter=len(it), test=len(test), mean_len=float(L.mean()),
              p50=int(np.median(L)), p95=int(np.percentile(L, 95)),
              frac_dropped_long=None)
    st["examples"] = [tk.decode(x) for x in tr[:5]]
    json.dump(st, open(f"{d}/stats.json", "w"), indent=1)
    print(ds, json.dumps({k: v for k, v in st.items() if k != "examples"}), flush=True)
    for e in st["examples"]:
        print("   ", e)


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["ts", "lm1b"]:
        build(ds)

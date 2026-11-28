"""Traj_Match standalone molecular evaluator. One pipeline for every method (DiGress, DeFoG, TM variants, ours).

Input: a pickle holding a list of generated graphs, each a pair (atom_types[N] int, edge_types[N,N] int).
  - atom_types index into ATOM_DECODER.
  - edge_types: 0 = none, 1 = single, 2 = double, 3 = triple (the DeFoG convention).
Validity follows DeFoG exactly:
  - build the molecule without charge correction and sanitize it;
  - if that succeeds the sample is valid, and its largest fragment gives the SMILES.
Metrics follow GDSS/DeFoG/TM-paper ZINC conventions:
  - Val, Uniq, Nov: percentages.
  - FCD: fcd_torch, valid generated SMILES vs test SMILES.
  - NSPDK: MMD of EDeN NSPDK features, valid generated mols vs test mols.
  - Scaf: MOSES-style cosine similarity of Bemis-Murcko scaffold counts vs test.

Usage:
  python -I eval_mol.py --gen samples.pkl --data /shared_data0/edonson/traj_match/data/zinc --out metrics.json
  python -I eval_mol.py --selftest ...   # train-subset SMILES vs test, as a sanity floor
"""
import argparse, json, os, pickle, sys, time
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ATOM_DECODER = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]  # DeFoG ZINC, remove_h
NSPDK_CAP = 2000  # molecules per side for the NSPDK kernel
BONDS = [None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE]


def build_mol(atom_types, edge_types):
    m = Chem.RWMol()
    for a in atom_types:
        m.AddAtom(Chem.Atom(ATOM_DECODER[int(a)]))
    n = len(atom_types)
    et = np.asarray(edge_types)
    for i in range(n):
        for j in range(i + 1, n):
            b = int(et[i, j])
            if b > 0:
                m.AddBond(i, j, BONDS[b])
    return m


def valid_smiles(mol):
    """DeFoG compute_validity: sanitize; take largest fragment. Returns canonical SMILES or None."""
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    try:
        frags = Chem.rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        largest = max(frags, default=mol, key=lambda m: m.GetNumAtoms())
        return Chem.MolToSmiles(largest)
    except Exception:
        return None


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else Chem.MolToSmiles(m)


def load_split_smiles(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "zinc250k.csv"))
    vidx = set(pd.read_json(os.path.join(data_dir, "valid_idx_zinc250k.json"))[0].tolist())
    smi = df["smiles"].tolist()
    test = [s for i, s in enumerate(smi) if i in vidx]
    train = [s for i, s in enumerate(smi) if i not in vidx]
    return train, test


def load_iter_smiles(data_dir, subset_n, seed=0):
    """The 5% iteration split carved out of the training subset (proposal sec 4.3: action-space search is
    rewarded on the iteration set, never on validation or test). subset rows are zinc250k.csv row indices."""
    sub = json.load(open(os.path.join(data_dir, f"subset_N{subset_n}_seed{seed}.json")))
    smi = pd.read_csv(os.path.join(data_dir, "zinc250k.csv"))["smiles"].tolist()
    return [smi[i] for i in sub["iter_rows"]]


def mol_to_nx(mol):
    import networkx as nx
    g = nx.Graph()
    for a in mol.GetAtoms():
        g.add_node(a.GetIdx(), label=a.GetSymbol())
    for b in mol.GetBonds():
        g.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), label=int(b.GetBondTypeAsDouble()))
    return g


def nspdk_mmd(mols_a, mols_b):
    """GDSS-style NSPDK MMD (linear kernel on normalized EDeN features)."""
    from eden.graph import vectorize
    X = vectorize([mol_to_nx(m) for m in mols_a], complexity=4, discrete=True)
    Y = vectorize([mol_to_nx(m) for m in mols_b], complexity=4, discrete=True)
    return float(X.dot(X.T).mean() + Y.dot(Y.T).mean() - 2 * X.dot(Y.T).mean())


def scaffold(smi):
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi))
        return s if s else None
    except Exception:
        return None


def cos_counter(a, b):
    keys = list(set(a) | set(b))
    va = np.array([a.get(k, 0) for k in keys], float)
    vb = np.array([b.get(k, 0) for k in keys], float)
    if not va.any() or not vb.any():
        return 0.0
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


def _patch_sqrtm():
    """fcd_torch calls scipy.linalg.sqrtm(..., disp=False), removed in scipy >= 1.17."""
    import inspect
    from scipy import linalg
    if "disp" in inspect.signature(linalg.sqrtm).parameters:
        return
    orig = linalg.sqrtm

    def sqrtm(A, disp=True, blocksize=64):
        r = orig(A)
        return r if disp else (r, 0.0)

    linalg.sqrtm = sqrtm


def fcd_score(gen, ref, device):
    _patch_sqrtm()
    from fcd_torch import FCD
    return float(FCD(device=device, n_jobs=8)(gen, ref))


def evaluate(gen_smiles_or_none, train_smiles, test_smiles, device="cuda", skip=()):
    n = len(gen_smiles_or_none)
    valid = [s for s in gen_smiles_or_none if s is not None]
    out = {"n_generated": n, "validity": 100.0 * len(valid) / max(n, 1)}
    uniq = set(valid)
    out["uniqueness"] = 100.0 * len(uniq) / max(len(valid), 1)
    train_set = set(train_smiles)
    out["novelty"] = 100.0 * len([s for s in uniq if s not in train_set]) / max(len(uniq), 1)
    t = time.time()
    if "fcd" not in skip and valid:
        out["fcd"] = fcd_score(valid, test_smiles, device)
    if "nspdk" not in skip and valid:
        # NSPDK builds a dense-ish kernel between the two sets, so both sides are capped at NSPDK_CAP molecules
        # (deterministic subsample, identical reference across methods). Documented in the write-up.
        rs = np.random.default_rng(0)
        g = valid if len(valid) <= NSPDK_CAP else [valid[i] for i in rs.choice(len(valid), NSPDK_CAP, replace=False)]
        r = test_smiles if len(test_smiles) <= NSPDK_CAP else [test_smiles[i] for i in rs.choice(len(test_smiles), NSPDK_CAP, replace=False)]
        out["nspdk_n_gen"], out["nspdk_n_ref"] = len(g), len(r)
        out["nspdk"] = nspdk_mmd([Chem.MolFromSmiles(s) for s in g], [Chem.MolFromSmiles(s) for s in r])
    if "scaf" not in skip and valid:
        out["scaf"] = cos_counter(Counter(filter(None, map(scaffold, valid))), Counter(filter(None, map(scaffold, test_smiles))))
    out["metric_seconds"] = time.time() - t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", help="pickle: list of (atom_types, edge_types)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", type=int, default=0, help="N train molecules evaluated vs test (sanity floor)")
    ap.add_argument("--skip", default="", help="comma list of fcd,nspdk,scaf")
    ap.add_argument("--ref", default="test", choices=["test", "iter"],
                    help="reference set for FCD/NSPDK/scaffold: the benchmark test split (reporting) or the "
                         "5%% iteration split (action-space search rewards, proposal sec 4.3)")
    ap.add_argument("--subset", type=int, default=50000, help="subset size, only used by --ref iter")
    a = ap.parse_args()
    train, test = load_split_smiles(a.data)
    train_c = [c for c in map(canon, train) if c]
    if a.ref == "iter":
        test_c = [c for c in map(canon, load_iter_smiles(a.data, a.subset)) if c]
    else:
        test_c = [c for c in map(canon, test) if c]
    if a.selftest:
        rng = np.random.default_rng(0)
        gen = [train_c[i] for i in rng.choice(len(train_c), a.selftest, replace=False)]
        res = evaluate(gen, [], test_c, a.device, set(filter(None, a.skip.split(","))))
        res["note"] = f"selftest: {a.selftest} random TRAIN molecules vs test (novelty vs empty set)"
    else:
        graphs = pickle.load(open(a.gen, "rb"))
        gen = [valid_smiles(build_mol(at, et)) for at, et in graphs]
        res = evaluate(gen, train_c, test_c, a.device, set(filter(None, a.skip.split(","))))
        res["gen_file"] = a.gen
    res["n_test_ref"] = len(test_c)
    res["ref"] = a.ref
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

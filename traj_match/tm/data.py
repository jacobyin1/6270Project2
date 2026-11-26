"""ZINC250K data for Traj_Match: a shared subset definition plus graph loading that matches DeFoG preprocessing.

The subset file is shared by ALL methods (DeFoG/DiGress through the patched zinc_dataset.py, and the TM models).
Path: <data>/subset_N{N}_seed{S}.json, containing {"train_rows": [...], "iter_rows": [...]}.
Row ids are rows of zinc250k.csv. The standard GDSS/DeFoG split puts valid_idx in val/test and all other rows in train.
A 5% iteration set is carved out of the subset (proposal sec 5.1).
"""
import csv, json, os, random

# ZINC250K marginals (DeFoG ZINCinfos: node_types / edge_types), used by BondEdit's source distribution.
ATOM_MARG = [7.3678e-01, 1.2211e-01, 9.9746e-02, 1.3745e-02, 2.4428e-05, 1.7806e-02, 7.4231e-03, 2.2057e-03, 1.5522e-04]
EDGE_MARG = [9.0658e-01, 6.9411e-02, 2.3771e-02, 2.3480e-04]

TYPES = {"C": 0, "N": 1, "O": 2, "F": 3, "P": 4, "S": 5, "Cl": 6, "Br": 7, "I": 8}


def split_rows(data_dir):
    """Stdlib only, so the subset file can be written on the login node (no numpy/pandas there)."""
    with open(os.path.join(data_dir, "zinc250k.csv"), newline="") as f:
        smiles = [r["smiles"] for r in csv.DictReader(f)]
    vidx = set(json.load(open(os.path.join(data_dir, "valid_idx_zinc250k.json"))))
    train = [i for i in range(len(smiles)) if i not in vidx]
    return smiles, train, sorted(vidx)


def subset_path(data_dir, n, seed):
    return os.path.join(data_dir, f"subset_N{n}_seed{seed}.json")


def make_subset(data_dir, n, seed=0, iter_frac=0.05):
    p = subset_path(data_dir, n, seed)
    if os.path.exists(p):
        return json.load(open(p))
    _, train, _ = split_rows(data_dir)
    rows = random.Random(seed).sample(train, n)
    n_iter = int(round(iter_frac * n))
    d = {"train_rows": sorted(rows[: n - n_iter]), "iter_rows": sorted(rows[n - n_iter:]), "n": n, "seed": seed,
         "iter_frac": iter_frac, "source": "zinc250k.csv rows outside valid_idx (GDSS/DeFoG train split)"}
    json.dump(d, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    return d


def smiles_to_graph(smi):  # needs rdkit+numpy (inside pod)
    """Same as DeFoG ZINCDataset.process: no sanitize, RemoveHs, Kekulize(clearAromaticFlags), charges dropped."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.rdchem import BondType as BT
    bonds = {BT.SINGLE: 1, BT.DOUBLE: 2, BT.TRIPLE: 3}
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    mol = Chem.RemoveHs(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    n = mol.GetNumAtoms()
    atom = np.array([TYPES[a.GetSymbol()] for a in mol.GetAtoms()], np.int64)
    bond = np.zeros((n, n), np.int64)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond[i, j] = bond[j, i] = bonds[b.GetBondType()]
    return atom, bond


def load_graphs(data_dir, rows, cache=None):
    import numpy as np
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return list(z["graphs"])
    smiles, _, _ = split_rows(data_dir)
    graphs = [smiles_to_graph(smiles[r]) for r in rows]
    if cache:  # atomic: concurrent pods must not read a half-written cache
        arr = np.empty(len(graphs), dtype=object)
        arr[:] = graphs
        tmp = f"{cache}.{os.getpid()}.tmp"
        np.savez(tmp, graphs=arr)
        os.replace(tmp + ".npz" if not tmp.endswith(".npz") else tmp, cache)
    return graphs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = make_subset(a.data, a.n, a.seed)
    print(len(d["train_rows"]), "train rows,", len(d["iter_rows"]), "iteration rows ->", subset_path(a.data, a.n, a.seed))

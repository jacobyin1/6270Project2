"""Structural shape of a generated set, to separate "wrong motifs" from "wrong size distribution".

CompoGrow's NSPDK is 5-9x worse than every other method while its FCD sits inside AtomGrow's range
(docs/baseline_decisions.md). NSPDK compares neighbourhood subgraph distributions, so it is sensitive both
to the local motifs a vocabulary imposes and to gross size differences. These are very different defects
with different fixes, and this tells them apart cheaply: atom count, ring count, ring-size histogram and
degree histogram for a generated pickle against the test split.
"""
import argparse, collections, json, os, pickle, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from eval_mol import build_mol, valid_smiles, load_split_smiles    # noqa: E402
from rdkit import Chem, RDLogger                                  # noqa: E402
RDLogger.DisableLog("rdApp.*")


def shape(mols):
    n = len(mols)
    if not n:
        return {}
    atoms = [m.GetNumAtoms() for m in mols]
    rings = [m.GetRingInfo().NumRings() for m in mols]
    rsz = collections.Counter()
    deg = collections.Counter()
    for m in mols:
        for r in m.GetRingInfo().AtomRings():
            rsz[len(r)] += 1
        for a in m.GetAtoms():
            deg[a.GetDegree()] += 1
    tot_deg = sum(deg.values()) or 1
    tot_rsz = sum(rsz.values()) or 1
    return {
        "n": n,
        "atoms_mean": round(sum(atoms) / n, 2),
        "atoms_p10": sorted(atoms)[n // 10],
        "atoms_p90": sorted(atoms)[9 * n // 10],
        "rings_mean": round(sum(rings) / n, 3),
        "ring_sizes": {str(k): round(v / tot_rsz, 4) for k, v in sorted(rsz.items()) if k <= 8},
        "degrees": {str(k): round(v / tot_deg, 4) for k, v in sorted(deg.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True, help="one or more gen.pkl files")
    ap.add_argument("--data", default="/shared_data0/edonson/traj_match/data/zinc")
    ap.add_argument("--n", type=int, default=2000, help="molecules per set, matching NSPDK's subsample")
    a = ap.parse_args()

    out = {}
    _train, test = load_split_smiles(a.data)
    tm = [Chem.MolFromSmiles(s) for s in test[: a.n]]
    out["test"] = shape([m for m in tm if m is not None])

    for g in a.gen:
        graphs = pickle.load(open(g, "rb"))[: a.n]
        mols = []
        for at, et in graphs:
            s = valid_smiles(build_mol(at, et))
            if s:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    mols.append(m)
        out[os.path.basename(os.path.dirname(g))] = shape(mols)

    for k, v in out.items():
        print(f"{k:24s} n={v['n']:5d} atoms={v['atoms_mean']:5.2f} (p10 {v['atoms_p10']:2d} p90 {v['atoms_p90']:2d}) "
              f"rings={v['rings_mean']:5.3f}")
        print(f"{'':24s}   ring sizes {v['ring_sizes']}")
        print(f"{'':24s}   degrees    {v['degrees']}")
    print()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

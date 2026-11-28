"""Reward for an LLM-proposed action vocabulary (proposal §4.3, Eq. 10): R(y) = Q_iter(theta_y, y) - lambda*C(y).

Q_iter is read on the 5% ITERATION split, never on validation or test (§4.3, "Data separation and final
selection"). Quality and cost are *also* reported separately, because §4.3 is explicit that the reward is a
search objective and not a claim that quality can be normalized by compute.

  Q = -(FCD + 10 * invalid_fraction)      FCD is the primary distributional metric; invalidity is penalized
                                          on a comparable scale (10 FCD units per 100% invalid)
  C = mean actions per molecule / 25      declared sampling cost, normalized by AtomGrow's 25.0 so that
                                          C = 1 means "no cheaper than the primitive vocabulary"
  R = Q - lambda * C

A proposal that failed to train, produced no admissible template, or generated nothing valid receives
R_FAIL, the fixed low reward §4.3 requires for inadmissible proposals.
"""
import argparse, glob, json, os

R_FAIL = -100.0


def reward(metrics, n_actions, lam):
    if not metrics or not metrics.get("n_generated"):
        return R_FAIL, None, None
    val = metrics.get("validity", 0.0) / 100.0
    fcd = metrics.get("fcd")
    if fcd is None:
        return R_FAIL, None, None
    q = -(float(fcd) + 10.0 * (1.0 - val))
    c = (n_actions / 25.0) if n_actions else 1.0
    return q - lam * c, q, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round_dir", required=True, help="llm_propose output dir for one round")
    ap.add_argument("--runs", required=True, help="dir holding e2 proxy runs, one per proposal")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    props = json.load(open(os.path.join(a.round_dir, "proposals.json")))
    pending = []
    for p in props:
        run = os.path.join(a.runs, f"p{p['id']}")
        met = None
        mp = os.path.join(run, "metrics.json")
        if os.path.exists(mp):
            met = json.load(open(mp))
        elif os.path.exists(os.path.join(a.round_dir, f"lib{p['id']}.json")):
            # An admissible library whose proxy run has not finished is PENDING, not failed. Scoring it
            # R_FAIL and feeding that back would teach the policy that a perfectly good proposal was
            # rejected, so these are flagged and the round is marked incomplete.
            pending.append(p["id"])
        # mean actions per molecule, logged by the trainer when it builds trajectories
        n_act = None
        tp = os.path.join(run, "traj_stats.json")
        if os.path.exists(tp):
            n_act = json.load(open(tp)).get("mean_actions")
        r, q, c = reward(met, n_act, a.lam)
        p["pending"] = p["id"] in pending
        p["reward"] = round(r, 4)
        p["quality"] = None if q is None else round(q, 4)
        p["cost"] = None if c is None else round(c, 4)
        p["metrics"] = met
        p["mean_actions"] = n_act
    out = a.out or os.path.join(a.round_dir, "scores.json")
    json.dump(props, open(out, "w"), indent=1)
    scored = [p for p in props if p["reward"] > R_FAIL]
    best = max(props, key=lambda p: p["reward"]) if props else None
    print(json.dumps({"proposals": len(props), "scored": len(scored),
                      "pending": pending,
                      "failed": len(props) - len(scored) - len(pending),
                      "complete": not pending,
                      "best_id": best and best["id"], "best_reward": best and best["reward"],
                      "best_quality": best and best["quality"], "best_cost": best and best["cost"]}, indent=1))
    print(f"wrote {out}")
    if pending:
        print(f"ROUND INCOMPLETE: {len(pending)} admissible proposals have no proxy run yet "
              f"(ids {pending}). Do not run the next propose round on this scores.json -- the pending "
              f"proposals would be fed back as rejections.")


if __name__ == "__main__":
    main()

"""Print the per-horizon forecasting metrics for whichever runs exist."""

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(pattern="fc_*.json"):
    paths = sorted(glob.glob(os.path.join(HERE, "results", "raw", pattern)))
    if not paths:
        print("no forecasting runs found")
        return 1
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        if not d.get("eval_res") or "ours" not in d["eval_res"]:
            continue
        ours = d["eval_res"]["ours"]
        ks = sorted(ours, key=int)
        setting = "univariate" if "univar" in os.path.basename(p) else "multivariate"
        print(f"--- {d['dataset']} {setting}  (train {d['training_time_sec']:.0f}s, "
              f"encode {d['eval_res']['ts2vec_infer_time']:.0f}s) ---")
        print(f"{'H':>5} {'normMSE':>9} {'normMAE':>9} {'rawMSE':>10} {'rawMAE':>9}")
        for h in ks:
            m = ours[h]
            print(f"{h:>5} {m['norm']['MSE']:>9.4f} {m['norm']['MAE']:>9.4f} "
                  f"{m['raw']['MSE']:>10.4f} {m['raw']['MAE']:>9.4f}")
        avg = lambda s, k: sum(ours[h][s][k] for h in ks) / len(ks)
        print(f"{'AVG':>5} {avg('norm', 'MSE'):>9.4f} {avg('norm', 'MAE'):>9.4f} "
              f"{avg('raw', 'MSE'):>10.4f} {avg('raw', 'MAE'):>9.4f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

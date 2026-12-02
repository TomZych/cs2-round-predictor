import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import log_loss

from parse_demos import parse_demo
from train_rounds import PRO_CSV, load_rounds, build_xy, make_models

# Live demo: parse one raw .dem file, train on all pro rounds, print round-by-round win probabilities
# Usage: python src/demo.py data/demos/hue/<file>.dem


# Text bar for a probability, e.g. 0.70 -> 14 of 20 blocks
def bar(p, width=20):
    filled = int(round(p * width))
    return "#" * filled + "." * (width - filled)


# Train on all pro rounds, predict every round of the demo, and print a table from the starting-CT team's view
def main(path):
    pro = load_rounds(PRO_CSV)
    X_pro, y_pro = build_xy(pro)
    model = make_models()["XGBoost"][0].fit(X_pro, y_pro)

    rounds = parse_demo(Path(path))
    X, _ = build_xy(rounds, columns=X_pro.columns)
    p_ct = model.predict_proba(X)[:, 1]

    a_is_ct = (rounds["round_num"] <= 12).values          # team A starts on CT; sides swap after round 12
    p_a = np.where(a_is_ct, p_ct, 1 - p_ct)
    won_a = np.where(a_is_ct, rounds["ct_won"], 1 - rounds["ct_won"])
    score_a = np.where(a_is_ct, rounds["ct_score"], rounds["t_score"])
    score_b = np.where(a_is_ct, rounds["t_score"], rounds["ct_score"])
    equip_a = np.where(a_is_ct, rounds["ct_equip"], rounds["t_equip"])
    equip_b = np.where(a_is_ct, rounds["t_equip"], rounds["ct_equip"])

    print(f"\nTrained XGBoost on {len(pro):,} pro rounds. Team A = team that started on CT.\n")
    print(" Rnd  Score   Equip A vs B      P(A wins)                     Result")
    for i, r in enumerate(rounds["round_num"]):
        if r == 13:
            print("      --- halftime: sides swap ---")
        called = (p_a[i] >= 0.5) == bool(won_a[i])
        result = ("A won " if won_a[i] else "B won ") + ("(model right)" if called else "(upset)")
        print(f" {r:>3}  {score_a[i]:>2}-{score_b[i]:<2}  ${equip_a[i]/1000:>5.1f}k vs ${equip_b[i]/1000:>5.1f}k  "
              f"{p_a[i]:.2f} {bar(p_a[i])}  {result}")

    right = int(((p_a >= 0.5) == won_a.astype(bool)).sum())
    print(f"\nModel called {right} of {len(rounds)} rounds. "
          f"Log loss {log_loss(won_a, p_a, labels=[0, 1]):.3f} (coin flip = 0.693).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/demo.py <path to .dem file>")
        sys.exit(1)
    main(sys.argv[1])

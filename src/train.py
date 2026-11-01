import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score, roc_auc_score

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve



ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# load_data(region)
# Reads data/processed/matches_<region>.csv into a pandas DataFrame (a table).
# Drops rows with missing values, since sklearn models can't handle blanks.
# Returns the table, or None if the CSV doesn't exist yet.
def load_data(region="EU"):
    csv_file = PROCESSED_DIR / f"matches_{region}.csv"
    if not csv_file.exists():
        print(f"No table for {region} at {csv_file}. "
              f"Run: python src/features.py {region}")
        return None
    df = pd.read_csv(csv_file)
    df = df.dropna()

    before = len(df)
    df = df[df["team1_win_prob"] > 0] # keep only rows where FACEIT gave a real probability
    print(f"Dropped {before - len(df)} rows with no FACEIT probability")

    return df

# evaluate(name, y_true, probs)
# Scores a set of predictions against what really happened, and prints one line.
#   y_true = real results (1 = team 1 won, 0 = team 2 won)
#   probs  = predicted chance (0 to 1) that team 1 wins
# Metrics: log_loss and brier (lower is better), accuracy (higher is better).
# Takes data as arguments instead of loading anything, so it works for
# FACEIT's predictions and for any model we train.
def evaluate(name, y_true, probs):
    guesses = (probs >= 0.5).astype(int)
    ll = log_loss(y_true, probs)
    brier = brier_score_loss(y_true, probs)
    auc = roc_auc_score(y_true, probs)
    acc = accuracy_score(y_true, guesses)
    print(f"{name:<22} log_loss={ll:.4f}  brier={brier:.4f}  auc={auc:.3f}  acc={acc:.3f}")
    return {"model": name, "log_loss": ll, "brier": brier, "auc": auc, "accuracy": acc}

# build_xy(df)
# Splits the table into X (features the model learns from) and y (the answer).
#   y = team1_won
#   X = rating_diff, team1_skill, team2_skill, plus one 0/1 column per map
# team1_win_prob is deliberately left out: it is FACEIT's own prediction,
# so using it as a feature would leak the answer.
def build_xy(df):
    y = df["team1_won"]
    X = df[["rating_diff", "team1_skill", "team2_skill"]]
    maps = pd.get_dummies(df["map"], dtype=int)
    X = pd.concat([X, maps], axis=1)
    return X, y

def plot_calibration(y_true, probs_by_name, region):
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")       # the ideal diagonal
    for name in ["FACEIT", "Logistic regression", "Random forest"]:
        frac_true, mean_pred = calibration_curve(
            y_true, probs_by_name[name], n_bins=8, strategy="quantile"
        )
        plt.plot(mean_pred, frac_true, marker="o", label=name)
    plt.xlabel("Mean predicted probability (team 1 wins)")
    plt.ylabel("Actual fraction team 1 won")
    plt.title(f"Calibration ({region})")
    plt.legend()
    plt.savefig(FIG_DIR / f"calibration_{region}.png", dpi=200, bbox_inches="tight")
    plt.close()

def make_models():
    return {
        "Class prior": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=50, n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }


def multi_seed(X, y, faceit_probs, region, seeds=(1, 2, 3, 4, 5)):
    rows = []                                               # one dict per (seed, model)
    for seed in seeds:
        X_train, X_test, y_train, y_test, faceit_train, faceit_test = train_test_split(
            X, y, faceit_probs, test_size=0.2, random_state=seed    # different split each pass
        )
        rows.append({"seed": seed, "model": "FACEIT",
                     "log_loss": log_loss(y_test, faceit_test),
                     "auc": roc_auc_score(y_test, faceit_test)})
        for name, model in make_models().items():           # fresh untrained models per seed
            model.fit(X_train, y_train)
            probs = model.predict_proba(X_test)[:, 1]
            rows.append({"seed": seed, "model": name,
                         "log_loss": log_loss(y_test, probs),
                         "auc": roc_auc_score(y_test, probs)})

    runs = pd.DataFrame(rows)                               # long table: 5 seeds x 5 models = 25 rows
    summary = runs.groupby("model").agg(
        log_loss_mean=("log_loss", "mean"),
        log_loss_std=("log_loss", "std"),
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
    ).round(4).sort_values("log_loss_mean")
    print(f"\nMean over {len(seeds)} random splits ({region}):")
    print(summary)

    pivot = runs.pivot(index="seed", columns="model", values="log_loss")
    for name in pivot.columns:
        if name != "FACEIT":
            wins = (pivot[name] < pivot["FACEIT"]).sum()    # seeds where this model had lower log loss
            print(f"{name:<22} beat FACEIT in {wins}/{len(pivot)} splits")

    summary.to_csv(PROCESSED_DIR / f"multiseed_{region}.csv")   # keep the index: it holds the model names


def main(region="EU"):
    df = load_data(region)

    if df is None:
        sys.exit(1)

    X, y = build_xy(df)
    print(f"Rows: {len(df)}  team1 win rate: {y.mean():.3f}")

    X_train, X_test, y_train, y_test, faceit_train, faceit_test = train_test_split(
        X, y, df["team1_win_prob"], test_size=0.2, random_state=42
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    results = []                                          # one dict per model
    all_probs = {}                                        # name -> test probabilities

    results.append(evaluate("FACEIT", y_test, faceit_test))
    all_probs["FACEIT"] = faceit_test

    models = make_models()

    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        results.append(evaluate(name, y_test, probs))
        all_probs[name] = probs

    out_file = PROCESSED_DIR / f"results_{region}.csv"
    pd.DataFrame(results).to_csv(out_file, index=False)   # list of dicts -> table -> CSV (same pattern as features.py)
    plot_calibration(y_test, all_probs, region)
    print(f"Saved {out_file.name} and calibration_{region}.png")
    multi_seed(X, y, df["team1_win_prob"], region)


if __name__ == "__main__":
    region = sys.argv[1] if len(sys.argv) > 1 else "EU"
    main(region)
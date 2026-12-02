import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score, roc_auc_score
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRO_CSV = PROCESSED_DIR / "rounds_pro.csv"
HUE_CSV = PROCESSED_DIR / "rounds_hue.csv"  # Hue's Valve matchmaking demos (parse_demos.py)

# Features the models see; IDs, the map name and the label are excluded
NUMERIC_FEATURES = [
    "is_pistol", "ct_score", "t_score", "ct_equip", "t_equip", "equip_diff",
    "ct_balance", "t_balance", "ct_armor", "t_armor",
    "ct_helmet", "t_helmet", "ct_defuser",
]
SCORE_FEATURES = ["ct_score", "t_score"]

# Fixed color per model (validated categorical palette), shared by every report figure
MODEL_COLORS = {
    "Logistic regression": "#257de0",
    "Random forest": "#f47230",
    "XGBoost": "#00b894",
    "Score-only LR": "#f2a600",
    "Gaussian NB": "#ee7fac",
}
INK, GRID, AXIS = "#2b2b2b", "#e7e7e7", "#c2c2c2"


# Apply the shared figure style: faint grid behind the data, no top/right spines
def style_axes(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=8)


# Read a round table CSV and drop rows with missing values; return None if the file is absent
def load_rounds(path):
    if not path.exists():
        print(f"No table at {path}")
        return None
    return pd.read_csv(path).dropna()


# Split a round table into features X and label y; reindex to `columns` so other datasets match the training layout
def build_xy(df, columns=None):
    X = pd.concat([df[NUMERIC_FEATURES], pd.get_dummies(df["map"], dtype=int)], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X, df["ct_won"]


# Return fresh, untrained models mapped to the feature columns each one uses (None = all)
def make_models():
    return {
        "Class prior": (DummyClassifier(strategy="prior"), None),
        "Score-only LR": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), SCORE_FEATURES),
        "Gaussian NB": (GaussianNB(), None),
        "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), None),
        "Random forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=50,
                                                 n_jobs=-1, random_state=42), None),
        "XGBoost": (XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                  random_state=42), None),
    }


# Score predicted probabilities against true labels and return the metrics as a dict
def evaluate(name, y_true, probs):
    ll = log_loss(y_true, probs)
    brier = brier_score_loss(y_true, probs)
    auc = roc_auc_score(y_true, probs)
    acc = accuracy_score(y_true, (probs >= 0.5).astype(int))
    print(f"{name:<22} log_loss={ll:.4f}  brier={brier:.4f}  auc={auc:.3f}  acc={acc:.3f}")
    return {"model": name, "log_loss": ll, "brier": brier, "auc": auc, "accuracy": acc}


# Fit every model on the training data; return their metrics and test-set probabilities
def fit_and_score(X_train, y_train, X_test, y_test):
    results, all_probs = [], {}
    for name, (model, cols) in make_models().items():
        cols = cols or list(X_train.columns)
        model.fit(X_train[cols], y_train)
        probs = model.predict_proba(X_test[cols])[:, 1]
        results.append(evaluate(name, y_test, probs))
        all_probs[name] = probs
    return results, all_probs


# Split by match so rounds from one series never appear in both train and test
def group_split(df, seed, test_size=0.2):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["match_id"]))
    return df.iloc[train_idx], df.iloc[test_idx]


# Plot predicted probability against observed CT win rate for each model
def plot_calibration(y_true, probs_by_name):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1, label="Perfectly calibrated")
    for name, probs in probs_by_name.items():
        if name == "Class prior":
            continue
        frac_true, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_true, marker="o", markersize=4, linewidth=1.6,
                color=MODEL_COLORS[name], label=name)
    style_axes(ax)
    ax.set_xlabel("Mean predicted P(CT wins round)", color=INK, fontsize=9)
    ax.set_ylabel("Observed CT win rate", color=INK, fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    fig.savefig(FIG_DIR / "calibration_rounds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Repeat the grouped split over several seeds and save mean/std metrics per model
def multi_seed(df, seeds=(1, 2, 3, 4, 5)):
    rows = []
    for seed in seeds:
        train_df, test_df = group_split(df, seed)
        X_train, y_train = build_xy(train_df)
        X_test, y_test = build_xy(test_df, columns=X_train.columns)
        print(f"\nSeed {seed}")
        results, _ = fit_and_score(X_train, y_train, X_test, y_test)
        rows += [{"seed": seed, **r} for r in results]

    runs = pd.DataFrame(rows)
    summary = runs.groupby("model").agg(
        log_loss_mean=("log_loss", "mean"), log_loss_std=("log_loss", "std"),
        brier_mean=("brier", "mean"), auc_mean=("auc", "mean"), auc_std=("auc", "std"),
    ).round(4).sort_values("log_loss_mean")
    print(f"\nMean over {len(seeds)} grouped splits:")
    print(summary)

    pivot = runs.pivot(index="seed", columns="model", values="log_loss")
    for name in pivot.columns:
        if name != "Class prior":
            wins = (pivot[name] < pivot["Class prior"]).sum()
            print(f"{name:<22} beat class prior in {wins}/{len(pivot)} splits")

    summary.to_csv(PROCESSED_DIR / "multiseed_rounds.csv")


# Train on all pro rounds and test on Hue's matchmaking rounds; skipped if that table is missing
def matchmaking_test(pro_df):
    mm_df = load_rounds(HUE_CSV)
    if mm_df is None:
        print("Skipping pro -> matchmaking test")
        return
    X_train, y_train = build_xy(pro_df)
    X_test, y_test = build_xy(mm_df, columns=X_train.columns)
    print(f"\nPro -> matchmaking: train {len(X_train)} rounds, test {len(X_test)} rounds")
    results, _ = fit_and_score(X_train, y_train, X_test, y_test)
    pd.DataFrame(results).to_csv(PROCESSED_DIR / "results_hue_rounds.csv", index=False)


# Run the main grouped split, the 5-seed check, and the optional matchmaking test
def main():
    df = load_rounds(PRO_CSV)
    if df is None:
        print("Run: python src/round_features.py")
        sys.exit(1)
    print(f"Rows: {len(df)}  matches: {df['match_id'].nunique()}  ct win rate: {df['ct_won'].mean():.3f}")

    train_df, test_df = group_split(df, seed=42)
    X_train, y_train = build_xy(train_df)
    X_test, y_test = build_xy(test_df, columns=X_train.columns)
    print(f"Train: {len(train_df)} rounds  Test: {len(test_df)} rounds")

    results, all_probs = fit_and_score(X_train, y_train, X_test, y_test)
    pd.DataFrame(results).to_csv(PROCESSED_DIR / "results_rounds.csv", index=False)
    plot_calibration(y_test, all_probs)
    print("Saved results_rounds.csv and calibration_rounds.png")

    multi_seed(df)
    matchmaking_test(df)


if __name__ == "__main__":
    main()

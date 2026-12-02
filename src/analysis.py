import json
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from train_rounds import (PRO_CSV, HUE_CSV, PROCESSED_DIR, FIG_DIR, NUMERIC_FEATURES,
                          MODEL_COLORS, INK, AXIS, style_axes,
                          load_rounds, build_xy, group_split, make_models)

SEEDS = (1, 2, 3, 4, 5)
SCORE = ["ct_score", "t_score"]
ECON = ["ct_equip", "t_equip", "equip_diff", "ct_balance", "t_balance",
        "ct_armor", "t_armor", "ct_helmet", "t_helmet", "ct_defuser"]
LABELS = {
    "is_pistol": "Pistol round", "ct_score": "CT score", "t_score": "T score",
    "ct_equip": "CT equipment value", "t_equip": "T equipment value",
    "equip_diff": "Equipment difference", "ct_balance": "CT cash left",
    "t_balance": "T cash left", "ct_armor": "CT players with armor",
    "t_armor": "T players with armor", "ct_helmet": "CT players with helmet",
    "t_helmet": "T players with helmet", "ct_defuser": "CT defuse kits", "map": "Map (one-hot)",
}


# Return a fresh untrained model by its name in make_models()
def new_model(name):
    return make_models()[name][0]


# Split with one seed and build aligned train/test matrices
def split_xy(df, seed):
    train_df, test_df = group_split(df, seed)
    X_tr, y_tr = build_xy(train_df)
    X_te, y_te = build_xy(test_df, columns=X_tr.columns)
    return train_df, test_df, X_tr, y_tr, X_te, y_te


# Feature-group ablation: same models and splits, different input columns
def ablation(df):
    rows = []
    for seed in SEEDS:
        _, _, X_tr, y_tr, X_te, y_te = split_xy(df, seed)
        maps = [c for c in X_tr.columns if c.startswith("de_")]
        groups = {
            "Score only": SCORE,
            "Economy only": ECON,
            "Economy + map": ECON + maps,
            "All features": list(X_tr.columns),
        }
        for group, cols in groups.items():
            for name in ("Logistic regression", "XGBoost"):
                model = new_model(name).fit(X_tr[cols], y_tr)
                p = model.predict_proba(X_te[cols])[:, 1]
                rows.append({"group": group, "model": name, "seed": seed,
                             "log_loss": log_loss(y_te, p), "auc": roc_auc_score(y_te, p)})
    runs = pd.DataFrame(rows)
    summary = runs.groupby(["group", "model"], sort=False).agg(
        log_loss_mean=("log_loss", "mean"), log_loss_std=("log_loss", "std"),
        auc_mean=("auc", "mean"), auc_std=("auc", "std")).round(4)
    summary.to_csv(PROCESSED_DIR / "ablation_rounds.csv")
    print("\nFeature-group ablation (5 grouped splits):\n", summary)
    return summary


# Learning curve: train on growing subsets of training series, score on the fixed test split
def learning_curve(df, fracs=(0.03, 0.06, 0.12, 0.25, 0.5, 1.0)):
    train_df, _, X_full, _, X_te, y_te = split_xy(df, seed=42)
    ids = np.random.default_rng(0).permutation(train_df["match_id"].unique())
    rows = []
    for frac in fracs:
        keep = ids[:max(2, int(len(ids) * frac))]
        sub = train_df[train_df["match_id"].isin(keep)]
        X_sub, y_sub = build_xy(sub, columns=X_full.columns)
        for name in ("Logistic regression", "Random forest", "XGBoost"):
            model = new_model(name).fit(X_sub, y_sub)
            rows.append({"model": name, "frac": frac, "rounds": len(sub),
                         "train_log_loss": log_loss(y_sub, model.predict_proba(X_sub)[:, 1]),
                         "test_log_loss": log_loss(y_te, model.predict_proba(X_te)[:, 1])})
    curve = pd.DataFrame(rows)
    curve.round(4).to_csv(PROCESSED_DIR / "learning_curve_rounds.csv", index=False)
    print("\nLearning curve:\n", curve.round(4))

    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for name, g in curve.groupby("model", sort=False):
        c = MODEL_COLORS[name]
        ax.plot(g["rounds"], g["test_log_loss"], color=c, linewidth=1.8, marker="o",
                markersize=4, label=f"{name} (test)")
        ax.plot(g["rounds"], g["train_log_loss"], color=c, linewidth=1.4, linestyle="--",
                marker="o", markersize=3, markerfacecolor="white", label=f"{name} (train)")
    style_axes(ax)
    ax.set_xscale("log")
    ax.set_xlabel("Training rounds (log scale)", color=INK, fontsize=9)
    ax.set_ylabel("Log loss", color=INK, fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower right")
    fig.savefig(FIG_DIR / "learning_curve_rounds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return curve


# Grouped permutation importance: shuffle one feature (or all map columns together) and measure the log-loss increase
def permutation_importance(model, X_te, y_te, repeats=5):
    rng = np.random.default_rng(0)
    base = log_loss(y_te, model.predict_proba(X_te)[:, 1])
    groups = {f: [f] for f in NUMERIC_FEATURES}
    groups["map"] = [c for c in X_te.columns if c.startswith("de_")]
    out = {}
    for name, cols in groups.items():
        deltas = []
        for _ in range(repeats):
            X_perm = X_te.copy()
            X_perm[cols] = X_te[cols].values[rng.permutation(len(X_te))]
            deltas.append(log_loss(y_te, model.predict_proba(X_perm)[:, 1]) - base)
        out[name] = float(np.mean(deltas))
    return pd.Series(out).sort_values()


# Feature importance: standardized LR coefficients and XGBoost permutation importance
def importance(df):
    _, _, X_tr, y_tr, X_te, y_te = split_xy(df, seed=42)
    lr = new_model("Logistic regression").fit(X_tr, y_tr)
    coefs = pd.Series(lr[-1].coef_[0], index=X_tr.columns)[NUMERIC_FEATURES].sort_values()
    xgb = new_model("XGBoost").fit(X_tr, y_tr)
    perm = permutation_importance(xgb, X_te, y_te)
    pd.DataFrame({"lr_coef_std": coefs, "xgb_perm_logloss": perm}).round(4).to_csv(
        PROCESSED_DIR / "importance_rounds.csv")
    print("\nLR standardized coefficients:\n", coefs.round(3))
    print("\nXGBoost permutation importance (log-loss increase):\n", perm.round(4))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    ax = axes[0]
    ax.barh([LABELS[f] for f in coefs.index], coefs.values, height=0.6,
            color=MODEL_COLORS["Logistic regression"])
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Coefficient per 1 std (toward CT win)", color=INK, fontsize=8.5)
    ax.set_title("(a) Logistic regression", color=INK, fontsize=9)
    ax = axes[1]
    ax.barh([LABELS[f] for f in perm.index], perm.values, height=0.6,
            color=MODEL_COLORS["XGBoost"])
    ax.set_xlabel("Log-loss increase when shuffled", color=INK, fontsize=8.5)
    ax.set_title("(b) XGBoost permutation importance", color=INK, fontsize=9)
    for ax in axes:
        style_axes(ax)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "importance_rounds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return coefs, perm


# Observed CT win rate by equipment-difference bin (all pro rounds)
def equip_curve(df, bins=20):
    df = df.assign(bin=pd.qcut(df["equip_diff"], bins, duplicates="drop"))
    g = df.groupby("bin", observed=True).agg(x=("equip_diff", "mean"), rate=("ct_won", "mean"),
                                             n=("ct_won", "size"))
    g.round(4).to_csv(PROCESSED_DIR / "equip_curve_rounds.csv", index=False)
    print("\nCT win rate by equipment-difference bin:\n", g.round(3))

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.axhline(df["ct_won"].mean(), color=AXIS, linestyle="--", linewidth=1)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.plot(g["x"] / 1000, g["rate"], color=MODEL_COLORS["Logistic regression"],
            linewidth=1.8, marker="o", markersize=4)
    ax.text(g["x"].min() / 1000, df["ct_won"].mean() + 0.02,
            f"overall CT win rate {df['ct_won'].mean():.3f}", fontsize=7, color=INK)
    style_axes(ax)
    ax.set_xlabel("CT minus T equipment value at round start ($ thousands)", color=INK, fontsize=8.5)
    ax.set_ylabel("Observed CT win rate", color=INK, fontsize=9)
    fig.savefig(FIG_DIR / "equip_curve_rounds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return g


# Map a round number to its type
def round_type(r):
    if r in (1, 13):
        return "Pistol (R1, R13)"
    if r in (2, 14):
        return "After pistol (R2, R14)"
    if r <= 24:
        return "Other regulation"
    return "Overtime (R25+)"


# Error analysis on the seed-42 test split: metrics per round type and per map
def breakdown(df):
    _, test_df, X_tr, y_tr, X_te, y_te = split_xy(df, seed=42)
    test_df = test_df.copy()
    for name in ("Logistic regression", "XGBoost"):
        test_df[name] = new_model(name).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    test_df["round_type"] = test_df["round_num"].map(round_type)

    def score(g):
        row = {"rounds": len(g), "ct_win_rate": g["ct_won"].mean()}
        for name in ("Logistic regression", "XGBoost"):
            row[f"{name} log loss"] = log_loss(g["ct_won"], g[name], labels=[0, 1])
            row[f"{name} AUC"] = roc_auc_score(g["ct_won"], g[name]) if g["ct_won"].nunique() > 1 else np.nan
        return pd.Series(row)

    by_type = test_df.groupby("round_type").apply(score, include_groups=False).round(4)
    by_map = test_df.groupby("map").apply(score, include_groups=False).round(4)
    by_type.to_csv(PROCESSED_DIR / "breakdown_round_type.csv")
    by_map.to_csv(PROCESSED_DIR / "breakdown_map.csv")
    print("\nBy round type:\n", by_type)
    print("\nBy map:\n", by_map)
    return by_type, by_map


# Win-probability trajectory for one matchmaking demo, from the view of the team that started on CT
def trajectory(pro_df, map_name="de_dust2"):
    hue = load_rounds(HUE_CSV)
    if hue is None:
        return None
    match = hue[hue["map"] == map_name].sort_values("round_num")
    assert match["match_id"].nunique() == 1 and match["round_num"].max() <= 24
    X_pro, y_pro = build_xy(pro_df)
    X_m, _ = build_xy(match, columns=X_pro.columns)
    first_half = (match["round_num"] <= 12).values
    won_a = np.where(first_half, match["ct_won"], 1 - match["ct_won"])
    probs = {}
    for name in ("Logistic regression", "XGBoost"):
        p_ct = new_model(name).fit(X_pro, y_pro).predict_proba(X_m)[:, 1]
        probs[name] = np.where(first_half, p_ct, 1 - p_ct)
    out = pd.DataFrame({"round": match["round_num"].values, "won_a": won_a, **probs})
    out.round(4).to_csv(PROCESSED_DIR / "trajectory_hue.csv", index=False)
    a_final, b_final = int(won_a.sum()), int(len(won_a) - won_a.sum())
    print(f"\nTrajectory ({map_name}): final {a_final}-{b_final} for the starting-CT team")
    print(out.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.axhline(0.5, color=AXIS, linewidth=1)
    ax.axvline(12.5, color=AXIS, linestyle="--", linewidth=1)
    ax.text(12.6, 1.07, "halftime: sides swap", fontsize=7, color=INK)
    for name, p in probs.items():
        ax.plot(out["round"], p, color=MODEL_COLORS[name], linewidth=1.8, marker="o",
                markersize=4, label=name)
    for r, w in zip(out["round"], out["won_a"]):
        ax.plot(r, 1.0 if w else 0.0, marker="o", markersize=6, color=INK,
                markerfacecolor=INK if w else "white", linestyle="none")
    style_axes(ax)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xticks(out["round"])
    ax.set_xlabel("Round", color=INK, fontsize=9)
    ax.set_ylabel("P(starting-CT team\nwins the round)", color=INK, fontsize=8.5)
    ax.plot([], [], marker="o", color=INK, linestyle="none", label="Round won (top) / lost (bottom)")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.savefig(FIG_DIR / "trajectory_hue.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# Pipeline overview diagram: data sources -> round table -> models -> evaluation
def pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    ax.set_xlim(-0.15, 10.15)
    ax.set_ylim(0.05, 2.95)
    ax.axis("off")
    boxes = {
        "hf": (0.0, 1.8, "Pro demos (HF dataset)\n1,977 maps, 859 series\nround-start economy"),
        "mm": (0.0, 0.2, "Hue's matchmaking demos\n8 maps (.dem files)\nparsed with demoparser2"),
        "table": (3.0, 1.0, "Round table, CT view\n18 shared columns\nscore before round\n+ economy + map"),
        "models": (5.8, 1.0, "6 models\nprior, score-only LR,\nGaussian NB, LR,\nRF, XGBoost"),
        "eval": (8.3, 1.8, "Pro test\n5 series-grouped\n80/20 splits"),
        "ood": (8.3, 0.2, "Matchmaking test\ntrain on all pro,\ntest on 155 rounds"),
    }
    w, h = {"hf": 2.4, "mm": 2.4, "table": 2.2, "models": 2.0, "eval": 1.7, "ood": 1.7}, 1.0
    for key, (x, y, text) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w[key], h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    facecolor="#f4f7fc", edgecolor=AXIS, linewidth=1))
        ax.text(x + w[key] / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#6b6b6b", linewidth=1))
    arrow(2.45, 2.3, 3.0, 1.75)
    arrow(2.45, 0.7, 3.0, 1.25)
    arrow(5.25, 1.5, 5.8, 1.5)
    arrow(7.85, 1.75, 8.3, 2.2)
    arrow(7.85, 1.25, 8.3, 0.8)
    fig.savefig(FIG_DIR / "pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Run every analysis and save a JSON of the headline numbers
def main():
    df = load_rounds(PRO_CSV)
    pipeline_figure()
    summary = {
        "ablation": ablation(df).reset_index().to_dict("records"),
        "equip_curve": equip_curve(df).to_dict("records"),
    }
    learning_curve(df)
    importance(df)
    breakdown(df)
    trajectory(df)
    (PROCESSED_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\nSaved figures to", FIG_DIR)


if __name__ == "__main__":
    main()

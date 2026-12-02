from pathlib import Path
import pandas as pd

# Paths: HF parquet inputs and processed CSV output
ROOT = Path(__file__).resolve().parent.parent
HF_DIR = ROOT / "data" / "raw" / "hf"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Output schema, shared with parse_demos.py so both sources match exactly
ROUND_COLUMNS = [
    "match_id", "map_uid", "map", "round_num", "is_pistol",
    "ct_score", "t_score", "ct_equip", "t_equip", "equip_diff",
    "ct_balance", "t_balance", "ct_armor", "t_armor",
    "ct_helmet", "t_helmet", "ct_defuser", "ct_won",
]

# Per-side economy columns and their short names
SIDE_COLUMNS = {
    "team_current_equip_value": "equip",
    "team_balance": "balance",
    "armor_players": "armor",
    "helmet_players": "helmet",
    "defuser_players": "defuser",
    "score": "score",
}


# Load the three HF parquet tables: maps, rounds, and team economy
def load_tables():
    maps = pd.read_parquet(HF_DIR / "full_maps.parquet")
    rounds = pd.read_parquet(HF_DIR / "full_rounds.parquet")
    econ = pd.read_parquet(HF_DIR / "full_team_round_economy.parquet")
    return maps, rounds, econ


# Keep analysis-eligible maps and attach the round winner and a won flag per team-side row
def add_labels(maps, rounds, econ):
    eligible = maps.loc[maps["analysis_eligible_v1"], ["map_uid"]]
    econ = econ.merge(eligible, on="map_uid")
    winners = rounds[["map_uid", "round_num", "winner_side"]]
    econ = econ.merge(winners, on=["map_uid", "round_num"])
    econ["won"] = (econ["side"] == econ["winner_side"]).astype(int)
    return econ


# Add each team's score before the round, tracked by roster so it survives the halftime side swap
def add_scores(econ):
    econ = econ.sort_values(["map_uid", "round_num"])
    wins_so_far = econ.groupby(["map_uid", "roster_uid"])["won"].cumsum()
    econ["score"] = wins_so_far - econ["won"]
    return econ


# Take one side's rows and rename its columns with a ct_/t_ prefix
def side_view(econ, side, prefix):
    rows = econ[econ["side"] == side]
    keep = ["match_id", "map_uid", "map_name", "round_num", "won"] + list(SIDE_COLUMNS)
    rows = rows[keep].rename(columns={old: f"{prefix}_{new}" for old, new in SIDE_COLUMNS.items()})
    return rows.rename(columns={"won": f"{prefix}_won"})


# Build the CT-view round table: one row per round with ct_/t_ features and the ct_won label
def build_round_table(maps, rounds, econ):
    econ = add_scores(add_labels(maps, rounds, econ))
    ct = side_view(econ, "ct", "ct")
    t = side_view(econ, "t", "t")[["map_uid", "round_num", "t_score", "t_equip",
                                    "t_balance", "t_armor", "t_helmet"]]
    df = ct.merge(t, on=["map_uid", "round_num"])
    df = df.rename(columns={"map_name": "map"})
    df["equip_diff"] = df["ct_equip"] - df["t_equip"]
    df["is_pistol"] = df["round_num"].isin([1, 13]).astype(int)
    return df[ROUND_COLUMNS]


# Build the table, save it to data/processed/rounds_pro.csv, and print sanity checks
def main():
    maps, rounds, econ = load_tables()
    df = build_round_table(maps, rounds, econ)
    out = PROCESSED_DIR / "rounds_pro.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rounds to {out}")
    print(f"NaNs: {int(df.isna().sum().sum())}")
    print(f"ct_won mean: {df['ct_won'].mean():.3f}")


if __name__ == "__main__":
    main()

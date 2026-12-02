from pathlib import Path
import pandas as pd
from demoparser2 import DemoParser
from round_features import ROUND_COLUMNS, PROCESSED_DIR

# Paths: Hue's matchmaking demos in, CT-view round table out (same schema as rounds_pro.csv)
ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demos" / "hue"
OUT_CSV = PROCESSED_DIR / "rounds_hue.csv"

CT, T = 3, 2  # Source engine team numbers
PLAYER_FIELDS = ["team_num", "current_equip_value", "balance",
                 "armor_value", "has_helmet", "has_defuser"]


# Pair each round's freeze-end tick (start-of-round snapshot) with its winner ('ct' or 't')
def read_rounds(parser):
    starts = parser.parse_event("round_freeze_end")["tick"].tolist()
    ends = parser.parse_event("round_end")
    if len(starts) != len(ends) or any(s >= e for s, e in zip(starts, ends["tick"])):
        raise ValueError("round_freeze_end and round_end events do not pair up")
    return pd.DataFrame({
        "round_num": range(1, len(starts) + 1),
        "tick": starts,
        "winner": ends["winner"].str.lower().tolist(),
    })


# Read every player's economy at the freeze-end ticks; keep only CT/T players
def read_players(parser, ticks):
    players = parser.parse_ticks(PLAYER_FIELDS, ticks=ticks)
    players = players[players["team_num"].isin([CT, T])].copy()
    players["armor"] = (players["armor_value"] > 0).astype(int)
    return players


# Sum player economy into one row per (tick, side), matching the HF team_round_economy totals
def team_economy(players):
    return players.groupby(["tick", "team_num"]).agg(
        equip=("current_equip_value", "sum"),
        balance=("balance", "sum"),
        armor=("armor", "sum"),
        helmet=("has_helmet", "sum"),
        defuser=("has_defuser", "sum"),
    )


# For each round, True if the team that started on CT is on CT (handles halftime and overtime swaps)
def ct_is_starting_team(players, rounds):
    first = players[players["tick"] == rounds["tick"].iloc[0]]
    team_a = set(first.loc[first["team_num"] == CT, "steamid"])
    ct_players = players[players["team_num"] == CT]
    share = ct_players.groupby("tick")["steamid"].apply(lambda ids: ids.isin(team_a).mean())
    return rounds["tick"].map(share) > 0.5


# Build the CT-view round table for one demo, with each side's score before the round
def parse_demo(path):
    parser = DemoParser(str(path))
    map_name = parser.parse_header()["map_name"]
    rounds = read_rounds(parser)
    players = read_players(parser, rounds["tick"].tolist())
    econ = team_economy(players)
    rounds["ct_is_a"] = ct_is_starting_team(players, rounds)

    rows, a_wins, b_wins = [], 0, 0
    for r in rounds.itertuples():
        ct, t = econ.loc[(r.tick, CT)], econ.loc[(r.tick, T)]
        ct_score, t_score = (a_wins, b_wins) if r.ct_is_a else (b_wins, a_wins)
        ct_won = int(r.winner == "ct")
        rows.append({
            "match_id": path.stem, "map_uid": f"{path.stem}-1", "map": map_name,
            "round_num": r.round_num, "is_pistol": int(r.round_num in (1, 13)),
            "ct_score": ct_score, "t_score": t_score,
            "ct_equip": ct["equip"], "t_equip": t["equip"], "equip_diff": ct["equip"] - t["equip"],
            "ct_balance": ct["balance"], "t_balance": t["balance"],
            "ct_armor": ct["armor"], "t_armor": t["armor"],
            "ct_helmet": ct["helmet"], "t_helmet": t["helmet"],
            "ct_defuser": ct["defuser"], "ct_won": ct_won,
        })
        if ct_won == int(r.ct_is_a):  # the starting-CT team won this round
            a_wins += 1
        else:
            b_wins += 1

    print(f"{path.name[:40]:<42} {map_name:<11} rounds={len(rows):>2}  final={max(a_wins, b_wins)}-{min(a_wins, b_wins)}")
    return pd.DataFrame(rows, columns=ROUND_COLUMNS)


# Parse every demo in DEMO_DIR, save rounds_hue.csv, and print sanity checks
def main():
    demos = sorted(DEMO_DIR.glob("*.dem"))
    if not demos:
        print(f"No demos in {DEMO_DIR}")
        return
    df = pd.concat([parse_demo(p) for p in demos], ignore_index=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} rounds from {len(demos)} demos to {OUT_CSV}")
    print(f"NaNs: {int(df.isna().sum().sum())}  ct_won mean: {df['ct_won'].mean():.3f}")
    print(f"Maps: {df.groupby('map')['match_id'].nunique().to_dict()}")


if __name__ == "__main__":
    main()

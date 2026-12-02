import json
import sys
#import time
from faceit_client import get
from pathlib import Path

#CONFIG
ROOT =  Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)



def pull_top_players(region="EU", num_players=20, matches_per_player=100):
    saved = 0
    out_dir = RAW_DIR / region
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking = get(f"/rankings/games/cs2/regions/{region}", {"limit": num_players})
    if ranking is None or not ranking["items"]:
        print("No rankings listed")
        return
    for player in ranking["items"]:
        player_history = get(f"/players/{player['player_id']}/history", {"game": "cs2", "limit": matches_per_player})
        if player_history is None:
            continue

        for item in player_history["items"]:
            file = out_dir / f"{item['match_id']}.json"
            if file.exists():
                continue

            match = get(f"/matches/{item['match_id']}")
            if match is None:
                continue

            file.write_text(json.dumps(match))
            saved += 1
            #time.sleep(0.1)

    print(f"Saved: {saved} matches from {region}")

if __name__ == "__main__":
    print("entry point reached, args:", sys.argv)
    if len(sys.argv) < 3:
        print('Usage: python src/collect.py search "name" | pull <hub_id> | top <region>')
        sys.exit(1)
    command, region = sys.argv[1], sys.argv[2]
    if command == "top":
        pull_top_players(region, num_players=20, matches_per_player=100)
    elif command == "top_specific":
        if len(sys.argv) < 5:
            print("top_specific: <region> <numplayers> <matchesperplayer>")
            sys.exit(1)
        pull_top_players(region, int(sys.argv[3]), int(sys.argv[4])) 
    else:
        print(f"Unknown command: {command}")
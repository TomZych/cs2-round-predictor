
import json
import sys
import time
from faceit_client import get
from pathlib import Path

#CONFIG
ROOT =  Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
if not RAW_DIR:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

#FUNCTIONS

def search_hubs(name, limit=10):
    result = get("/search/hubs", {"name":name, "game":"cs2","limit":limit})
    if result is None:
        print("No results")
        return 
    for hub in result["items"]:
        print(hub["competition_id"], "   ", hub["name"], "   ", hub["number_of_members"])

def pull_hub(hub_id, max_matches=500):
    saved = 0
    for offset in range(0, max_matches, 100):
        page = get(f"/hubs/{hub_id}/matches", {"offset": offset, "limit": 100})
        
        print(len(page["items"]) if page else None, page["items"][0] if page and page["items"] else "EMPTY")  # DEBUG

        if not page or not page["items"]:
            break
        for match in page["items"]:
            if match.get("status") != "finished":
                continue
            file = RAW_DIR / f"{match['match_id']}.json"
            file.write_text(json.dumps(match))
            saved += 1
        time.sleep(0.5)
    print(f"Saved {saved} matches to {RAW_DIR}")
#ENTRY POINT

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Insufficient arguement count")
        sys.exit(1)
    command = sys.argv[1]
    value = sys.argv[2]
    if command == "search":
        search_hubs(value)
    elif command == "pull":
        pull_hub(value)
    else:
        print("UNKNOWN COMMAND")
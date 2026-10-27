import json
import sys
from pathlib import Path
import pandas

#config: raw dir fopr input and process dir for output filepaths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed" 
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


#parse_match func to parse json in raw per match dict None of no
def parse_match(m):
    try:
        team1 = m["teams"]["faction1"]["stats"]
        team2 = m["teams"]["faction2"]["stats"]
        return {
            "match_id": m["match_id"],
            "map": m["voting"]["map"]["pick"][0],
            "team1_rating": team1["rating"],
            "team2_rating": team2["rating"],
            "rating_diff" : (team1["rating"] - team2["rating"]),
            "team1_skill" : team1["skillLevel"]["average"], #{} brackets so map?
            "team2_skill" : team2["skillLevel"]["average"],
            "team1_win_prob" : team1["winProbability"],
            "team2_win_prob" : team2["winProbability"],
            "team1_won" : 1 if m["results"]["winner"] == "faction1" else 0
        }
    except (KeyError, TypeError, IndexError):
        return None

def build_table(region="EU"):
    region_dir = RAW_DIR / region
    if not region_dir.exists():
        print(f"No data for {region} at {region_dir}")
        return

    #Loop thru each match file and append short parsed match to match_list
    #match_list is a list of dicts as m loads the dicts json format
    match_list = []
    for file in region_dir.glob("*.json"):
        m = json.loads(file.read_text())
        parsed_m = parse_match(m)
        if parsed_m is not None:
            match_list.append(parsed_m)

    #turns list of dicts into table
    # each dict - > row, the keys - > columns
    df = pandas.DataFrame(match_list)
    out_file = PROCESSED_DIR / f"matches_{region}.csv" #Builds path for specific region
    df.to_csv(out_file, index=False) #Inputs table into csv file
    print(f"Row count: {len(df)} saved to {out_file}")
    print(df.head()) #debug check to see if table was built outputs first 5 rows

#ENTRY POINT

if __name__ == "__main__":
    region = sys.argv[1] if len(sys.argv) > 1 else "EU"
    build_table(region)

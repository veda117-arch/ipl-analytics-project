import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def load_match_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_ball_by_ball(file_path):
    match = load_match_json(file_path)
    match_id = file_path.stem

    info = match["info"]
    season = info.get("season")
    venue = info.get("venue")
    teams = info.get("teams", [])
    winner = info.get("outcome", {}).get("winner")
    toss = info.get("toss", {})

    rows = []

    for innings_index, innings in enumerate(match["innings"], start=1):
        batting_team = innings["team"]

        for over_data in innings["overs"]:
            over_number = over_data["over"]

            for ball_index, delivery in enumerate(over_data["deliveries"], start=1):
                runs = delivery["runs"]

                wicket_type = None
                player_out = None

                if "wickets" in delivery:
                    wicket = delivery["wickets"][0]
                    wicket_type = wicket.get("kind")
                    player_out = wicket.get("player_out")

                rows.append({
                    "match_id": match_id,
                    "season": season,
                    "venue": venue,
                    "team1": teams[0] if len(teams) > 0 else None,
                    "team2": teams[1] if len(teams) > 1 else None,
                    "winner": winner,
                    "toss_winner": toss.get("winner"),
                    "toss_decision": toss.get("decision"),
                    "innings": innings_index,
                    "batting_team": batting_team,
                    "over": over_number,
                    "ball": ball_index,
                    "batter": delivery.get("batter"),
                    "bowler": delivery.get("bowler"),
                    "non_striker": delivery.get("non_striker"),
                    "runs_batter": runs.get("batter", 0),
                    "runs_extras": runs.get("extras", 0),
                    "runs_total": runs.get("total", 0),
                    "wicket_type": wicket_type,
                    "player_out": player_out,
                })

    return rows


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for file_path in RAW_DIR.glob("*.json"):
        all_rows.extend(extract_ball_by_ball(file_path))

    df = pd.DataFrame(all_rows)
    df.to_csv(PROCESSED_DIR / "ipl_ball_by_ball.csv", index=False)

    print(f"Saved {len(df)} deliveries")
    print("Output: data/processed/ipl_ball_by_ball.csv")


if __name__ == "__main__":
    main()
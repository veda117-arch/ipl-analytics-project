import pandas as pd


df = pd.read_csv("data/processed/ipl_ball_by_ball.csv")

match_runs = df.groupby(["match_id", "innings", "batting_team"]).agg(
    runs=("runs_total", "sum"),
    wickets=("player_out", lambda x: x.notna().sum())
).reset_index()

match_info = df.groupby("match_id").agg(
    season=("season", "first"),
    venue=("venue", "first"),
    team1=("team1", "first"),
    team2=("team2", "first"),
    winner=("winner", "first"),
    toss_winner=("toss_winner", "first"),
    toss_decision=("toss_decision", "first"),
).reset_index()

innings1 = match_runs[match_runs["innings"] == 1][["match_id", "batting_team", "runs", "wickets"]]
innings2 = match_runs[match_runs["innings"] == 2][["match_id", "batting_team", "runs", "wickets"]]

innings1 = innings1.rename(columns={
    "batting_team": "innings1_team",
    "runs": "innings1_runs",
    "wickets": "innings1_wickets"
})

innings2 = innings2.rename(columns={
    "batting_team": "innings2_team",
    "runs": "innings2_runs",
    "wickets": "innings2_wickets"
})

matches = match_info.merge(innings1, on="match_id", how="left")
matches = matches.merge(innings2, on="match_id", how="left")

matches["team1_win"] = (matches["team1"] == matches["winner"]).astype(int)

matches.to_csv("data/processed/ipl_matches.csv", index=False)

print("Saved data/processed/ipl_matches.csv")

import pandas as pd
from metrics import batter_metrics, bowler_metrics


df = pd.read_csv("data/processed/ipl_ball_by_ball.csv")

batters = batter_metrics(df)
bowlers = bowler_metrics(df)

batters.to_csv("data/processed/batter_metrics.csv", index=False)
bowlers.to_csv("data/processed/bowler_metrics.csv", index=False)

print("Saved batter_metrics.csv")
print("Saved bowler_metrics.csv")
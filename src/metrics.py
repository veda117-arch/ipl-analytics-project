import pandas as pd


def batter_metrics(ball_df):
    legal_balls = ball_df[ball_df["runs_extras"] == 0].copy()

    grouped = legal_balls.groupby("batter").agg(
        runs=("runs_batter", "sum"),
        balls=("ball", "count"),
    ).reset_index()

    boundaries = ball_df[ball_df["runs_batter"].isin([4, 6])]
    boundary_counts = boundaries.groupby("batter").size().reset_index(name="boundaries")

    dots = ball_df[ball_df["runs_total"] == 0]
    dot_counts = dots.groupby("batter").size().reset_index(name="dots")

    grouped = grouped.merge(boundary_counts, on="batter", how="left")
    grouped = grouped.merge(dot_counts, on="batter", how="left")

    grouped[["boundaries", "dots"]] = grouped[["boundaries", "dots"]].fillna(0)

    grouped["strike_rate"] = grouped["runs"] / grouped["balls"] * 100
    grouped["boundary_pct"] = grouped["boundaries"] / grouped["balls"] * 100
    grouped["dot_ball_pct"] = grouped["dots"] / grouped["balls"] * 100

    grouped["batting_impact_score"] = (
        grouped["strike_rate"] * 0.40
        + grouped["runs"] * 0.25
        + grouped["boundary_pct"] * 0.20
        - grouped["dot_ball_pct"] * 0.15
    )

    return grouped.sort_values("batting_impact_score", ascending=False)


def bowler_metrics(ball_df):
    grouped = ball_df.groupby("bowler").agg(
        runs_conceded=("runs_total", "sum"),
        balls=("ball", "count"),
    ).reset_index()

    wickets = ball_df[ball_df["wicket_type"].notna()]
    wicket_counts = wickets.groupby("bowler").size().reset_index(name="wickets")

    dots = ball_df[ball_df["runs_total"] == 0]
    dot_counts = dots.groupby("bowler").size().reset_index(name="dots")

    grouped = grouped.merge(wicket_counts, on="bowler", how="left")
    grouped = grouped.merge(dot_counts, on="bowler", how="left")

    grouped[["wickets", "dots"]] = grouped[["wickets", "dots"]].fillna(0)

    grouped["overs"] = grouped["balls"] / 6
    grouped["economy"] = grouped["runs_conceded"] / grouped["overs"]
    grouped["wicket_rate"] = grouped["wickets"] / grouped["balls"]
    grouped["dot_ball_pct"] = grouped["dots"] / grouped["balls"] * 100

    grouped["bowling_impact_score"] = (
        grouped["wicket_rate"] * 100 * 0.35
        + grouped["dot_ball_pct"] * 0.30
        - grouped["economy"] * 0.35
    )

    return grouped.sort_values("bowling_impact_score", ascending=False)
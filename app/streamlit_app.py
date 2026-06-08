import streamlit as st
import pandas as pd
import plotly.express as px
import joblib


st.set_page_config(page_title="IPL Analytics", layout="wide")

st.title("IPL Sports Analytics Dashboard")

ball_df = pd.read_csv("data/processed/ipl_ball_by_ball.csv")
matches = pd.read_csv("data/processed/ipl_matches.csv")
batters = pd.read_csv("data/processed/batter_metrics.csv")
bowlers = pd.read_csv("data/processed/bowler_metrics.csv")

page = st.sidebar.selectbox(
    "Choose page",
    ["Overview", "Batters", "Bowlers", "Teams", "Match Predictor"]
)

if page == "Overview":
    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Matches", matches["match_id"].nunique())
    col2.metric("Deliveries", len(ball_df))
    col3.metric("Seasons", matches["season"].nunique())

    wins = matches["winner"].value_counts().reset_index()
    wins.columns = ["team", "wins"]

    fig = px.bar(wins, x="team", y="wins", title="Team Wins")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Batters":
    st.subheader("Batter Advanced Metrics")

    top_batters = batters.head(20)

    fig = px.bar(
        top_batters,
        x="batter",
        y="batting_impact_score",
        title="Top Batters by Batting Impact Score"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(batters)

elif page == "Bowlers":
    st.subheader("Bowler Advanced Metrics")

    top_bowlers = bowlers.head(20)

    fig = px.bar(
        top_bowlers,
        x="bowler",
        y="bowling_impact_score",
        title="Top Bowlers by Bowling Impact Score"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(bowlers)

elif page == "Teams":
    st.subheader("Team Analysis")

    team = st.selectbox("Choose team", sorted(matches["team1"].dropna().unique()))

    team_matches = matches[
        (matches["team1"] == team) | (matches["team2"] == team)
    ]

    st.metric("Matches Played", len(team_matches))
    st.metric("Wins", (team_matches["winner"] == team).sum())

    venue_wins = team_matches.groupby("venue").apply(
        lambda x: (x["winner"] == team).mean()
    ).reset_index(name="win_rate")

    fig = px.bar(
        venue_wins,
        x="venue",
        y="win_rate",
        title=f"{team} Win Rate by Venue"
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "Match Predictor":
    st.subheader("Predict IPL Match Winner")

    model = joblib.load("outputs/ipl_match_model.pkl")

    teams = sorted(matches["team1"].dropna().unique())
    venues = sorted(matches["venue"].dropna().unique())

    team1 = st.selectbox("Team 1", teams)
    team2 = st.selectbox("Team 2", teams)
    venue = st.selectbox("Venue", venues)
    toss_winner = st.selectbox("Toss Winner", [team1, team2])
    toss_decision = st.selectbox("Toss Decision", ["bat", "field"])

    if st.button("Predict"):
        input_df = pd.DataFrame([{
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "toss_decision": toss_decision,
            "toss_winner_is_team1": int(toss_winner == team1),
        }])

        probability = model.predict_proba(input_df)[0][1]

        st.metric(f"Probability {team1} Wins", f"{probability:.2%}")
        st.metric(f"Probability {team2} Wins", f"{1 - probability:.2%}")
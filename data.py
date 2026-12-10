"""Data preparation for RashomonLLM.

Usage:  python data.py bank hct synthetic kuailive kuailive_rolling

Builds `data/<name>.csv` for each dataset from the raw downloads in `data/raw/` (see the README for the sources).
The target `kuailive_rolling` builds the rolling-history features of the KuaiLive scorecards from `data/kuailive.csv`.
Each table has a column `split` (learn, valid, or test), and the scores are reported on all records of the test
split. All splits are drawn with fixed seeds, so that they are the same in every run of this script. The synthetic data need no download, since they are generated from the known rules below.
The folder of the data can be changed with the environment variable RASHOMON_DATA.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("RASHOMON_DATA", os.path.join(ROOT, "data"))
RAW = os.path.join(DATA, "raw")
SEED = 2026

BANK_FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts",
                 "HasCrCard", "IsActiveMember", "EstimatedSalary"]


BANK_TARGET = "Exited"


def _split(df, strat, test_size=0.2, val_size=0.1):
    tr, te = train_test_split(df.index, test_size=test_size, random_state=SEED, stratify=strat.loc[df.index])
    le, va = train_test_split(tr, test_size=val_size / (1 - test_size), random_state=SEED, stratify=strat.loc[tr])
    s = pd.Series("learn", index=df.index)
    s.loc[va] = "valid"
    s.loc[te] = "test"
    return s


# ---------------------------------------------------------------------------
# Synthetic data with known rules
# ---------------------------------------------------------------------------
SYNTH_TRUTH = [
    # (claim id, feature(s), type, description used to score recovery)
    ("R1", ["X1"], "linear", "higher X1 increases the probability of y=1"),
    ("R2", ["X2"], "threshold", "X2 above 0.6 sharply increases the probability of y=1"),
    ("R3", ["X3"], "u_shape", "X3 has a U-shaped effect: values far from 0.5 increase y=1, values near 0.5 decrease it"),
    ("R4", ["X4", "X5"], "interaction", "high X4 increases y=1 only when X5 is high (above 0.5); otherwise X4 has no effect"),
    ("R5", ["X6|X7"], "interchangeable", "higher X6 (or equivalently X7, which is nearly identical) decreases the probability of y=1"),
]


SYNTH_IRRELEVANT = ["X8", "X9", "X10"]


def make_synthetic(n=20000, seed=SEED):
    rng = np.random.default_rng(seed)
    X = {f"X{i}": rng.uniform(0, 1, n) for i in range(1, 11)}
    X["X7"] = np.clip(X["X6"] + rng.normal(0, 0.03, n), 0, 1)       # interchangeable with X6
    z = (-1.0
         + 2.0 * X["X1"]
         + 2.0 * (X["X2"] > 0.6)
         + 6.0 * (X["X3"] - 0.5) ** 2 * 4 - 1.5
         + 3.0 * X["X4"] * (X["X5"] > 0.5)
         - 2.5 * X["X6"])
    p = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p)
    df = pd.DataFrame({k: np.round(v, 3) for k, v in X.items()})
    df["y"] = y
    df["p_true"] = p
    df.insert(0, "id", np.arange(n))
    return df


# ---------------------------------------------------------------------------
# KuaiLive click prediction table
# ---------------------------------------------------------------------------
def build_kuailive():
    """The first 60% of the 21-day log is the history window, from which all historical features are computed, and
    labelled exposures are drawn only from the later window, so that no feature uses information from the
    exposure it describes. The table keeps all clicks of the later window and an equal number of non-clicks drawn
    at random. The behavioural features describe the user's past sessions with the same streamer and with the same
    content category, computed from the history window only."""
    RAW = os.path.join(DATA, "raw", "KuaiLive")
    OUT = os.path.join(DATA, "kuailive.csv")
    HIST_FRAC, ALPHA, SEED = 0.6, 20.0, 42
    key = ["user_id", "live_id", "streamer_id", "timestamp"]

    pos = pd.read_csv(os.path.join(RAW, "click.csv"))
    pos["clicked"] = 1
    neg = pd.read_csv(os.path.join(RAW, "negative.csv"), usecols=key)
    neg["clicked"] = 0
    exp = pd.concat([pos[key + ["clicked"]], neg], ignore_index=True)
    del neg
    tmin, tmax = exp["timestamp"].min(), exp["timestamp"].max()
    cutoff = tmin + HIST_FRAC * (tmax - tmin)
    hist, lab = exp[exp["timestamp"] < cutoff], exp[exp["timestamp"] >= cutoff]
    g = hist["clicked"].mean()
    print(f"exposures {len(exp):,}; history {len(hist):,}; label window {len(lab):,}; history CTR {g:.4f}")


    def ctr_table(df, col, prefix):
        a = df.groupby(col)["clicked"].agg(["sum", "count"])
        a[f"{prefix}_ctr"] = (a["sum"] + ALPHA * g) / (a["count"] + ALPHA)
        a[f"{prefix}_n"] = a["count"]
        return a[[f"{prefix}_ctr", f"{prefix}_n"]]


    user_ctr = ctr_table(hist, "user_id", "user")
    strm_ctr = ctr_table(hist, "streamer_id", "streamer")
    room_cat = pd.read_csv(os.path.join(RAW, "room.csv"), usecols=["live_id", "live_content_category"]).drop_duplicates("live_id")
    cat_ctr = hist.merge(room_cat, on="live_id", how="left").groupby("live_content_category")["clicked"].mean().rename("cat_ctr")

    # --- behavioural history from clicks in the history window ---
    hc = pos[pos["timestamp"] < cutoff].merge(room_cat, on="live_id", how="left")
    pair = hc.groupby(["user_id", "streamer_id"]).agg(pair_clicks=("live_id", "size"),
                                                      pair_watch_min=("watch_live_time", "sum"),
                                                      pair_last_ts=("timestamp", "max")).reset_index()
    pair["pair_watch_min"] = pair["pair_watch_min"] / 60000.0
    ucat = hc.groupby(["user_id", "live_content_category"])["watch_live_time"].sum().rename("ucat_watch")
    utot = hc.groupby("user_id")["watch_live_time"].sum().rename("u_watch_total")
    del pos, hc

    labpos = lab[lab["clicked"] == 1]                                    # all clicks of the later window
    labneg = lab[lab["clicked"] == 0].sample(n=len(labpos), random_state=SEED)
    s = pd.concat([labpos, labneg], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    del exp, hist, lab
    s = s.merge(user_ctr, on="user_id", how="left").merge(strm_ctr, on="streamer_id", how="left")
    s["user_ctr"] = s["user_ctr"].fillna(g)
    s["user_n"] = s["user_n"].fillna(0).astype(int)
    s["streamer_ctr"] = s["streamer_ctr"].fillna(g)
    s["streamer_n"] = s["streamer_n"].fillna(0).astype(int)

    user = pd.read_csv(os.path.join(RAW, "user.csv"))
    user = user[["user_id", "age", "gender", "device_price", "fans_num", "follow_num", "accu_watch_live_cnt",
                 "accu_watch_live_duration", "is_live_streamer"]].rename(columns=lambda c: c if c == "user_id" else "u_" + c)
    streamer = pd.read_csv(os.path.join(RAW, "streamer.csv"))
    streamer = streamer[["streamer_id", "gender", "age", "live_operation_tag", "fans_user_num", "accu_live_cnt",
                         "accu_play_cnt"]].rename(columns=lambda c: c if c == "streamer_id" else "s_" + c)
    need = set(s["live_id"])
    parts = [ch[ch["live_id"].isin(need)] for ch in pd.read_csv(os.path.join(RAW, "room.csv"),
             usecols=["live_id", "live_type", "live_content_category"], chunksize=1_000_000)]
    room = pd.concat(parts).drop_duplicates("live_id").rename(columns={"live_type": "r_live_type",
                                                                       "live_content_category": "r_content_category"})
    d = (s.merge(user, on="user_id", how="left").merge(streamer, on="streamer_id", how="left")
          .merge(room, on="live_id", how="left"))
    d = d.merge(cat_ctr, left_on="r_content_category", right_index=True, how="left")
    d["cat_ctr"] = d["cat_ctr"].fillna(g)
    ts = pd.to_datetime(d["timestamp"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
    d["ctx_hour"] = ts.dt.hour
    d["ctx_dayofweek"] = ts.dt.dayofweek
    # behavioural features
    d = d.merge(pair, on=["user_id", "streamer_id"], how="left")
    d["pair_clicks"] = d["pair_clicks"].fillna(0).astype(int)
    d["pair_watch_min"] = d["pair_watch_min"].fillna(0).round(1)
    d["hours_since_pair_visit"] = ((d["timestamp"] - d["pair_last_ts"]) / 3.6e6).round(1)   # NaN = never visited
    d = d.merge(ucat.reset_index().rename(columns={"live_content_category": "r_content_category"}),
                on=["user_id", "r_content_category"], how="left").merge(utot, on="user_id", how="left")
    d["user_cat_watch_share"] = (d["ucat_watch"].fillna(0) / d["u_watch_total"]).fillna(0).round(3)
    for c in ("user_ctr", "streamer_ctr", "cat_ctr"):
        d[c] = d[c].round(3)

    FEATS = ["user_ctr", "user_n", "streamer_ctr", "streamer_n", "cat_ctr",
             "pair_clicks", "pair_watch_min", "hours_since_pair_visit", "user_cat_watch_share",
             "u_age", "u_gender", "u_device_price", "u_fans_num", "u_follow_num", "u_accu_watch_live_cnt",
             "u_accu_watch_live_duration", "u_is_live_streamer", "s_gender", "s_age", "s_live_operation_tag",
             "s_fans_user_num", "s_accu_live_cnt", "s_accu_play_cnt", "r_live_type", "r_content_category",
             "ctx_hour", "ctx_dayofweek"]
    d = d[["user_id", "live_id", "streamer_id", "timestamp", "clicked"] + FEATS].copy()
    d.insert(0, "id", np.arange(len(d)))

    # splits: 80% learn, 10% valid, and 10% test, drawn at random
    u = np.random.default_rng(2026).random(len(d))
    d["split"] = np.where(u < 0.8, "learn", np.where(u < 0.9, "valid", "test"))
    d.to_csv(OUT, index=False)
    print(d.shape, d["split"].value_counts().to_dict())
    print(d[FEATS].head(3).T)
    print("share with any past visit to the streamer:", round((d["pair_clicks"] > 0).mean(), 3))


# ---------------------------------------------------------------------------
# KuaiLive rolling-history features
# ---------------------------------------------------------------------------
ROLLING = os.path.join(DATA, "kuailive_rolling.parquet")


def build_kuailive_rolling():
    """Rolling-history features of the KuaiLive scorecards, saved by exposure `id` in `data/kuailive_rolling.parquet`.
    For each exposure, the features summarize the outcomes of the learning records with an earlier timestamp (e.g.,
    the click rate of the viewer over the previous three minutes), and each rate is smoothed toward `user_ctr` or
    `streamer_ctr`. The outcomes of the validation and test records do not enter any feature."""
    import shutil

    import duckdb

    def quoted(path):
        return "'" + path.replace("\\", "/").replace("'", "''") + "'"

    # (name, partition, window in minutes or None for all earlier records, smoothing strength, fallback rate)
    rates = [("user_3m", "user_id", 3, 1.5, "user_ctr"), ("user_15m", "user_id", 15, 2., "user_ctr"),
             ("user_60m", "user_id", 60, 3., "user_ctr"), ("user_3h", "user_id", 180, 4., "user_ctr"),
             ("user_24h", "user_id", 1440, 5., "user_ctr"),
             ("viewer_streamer", "user_id,streamer_id", None, 2.5, "user_ctr"),
             ("viewer_streamer_2h", "user_id,streamer_id", 120, 2., "user_ctr"),
             ("viewer_room", "user_id,live_id", None, 1.5, "user_ctr"),
             ("room_20m", "live_id", 20, 8., "streamer_ctr"),
             ("user_category_2h", "user_id,r_content_category", 120, 3., "user_ctr")]
    windows, sums, features = {}, [], []
    for name, part, span, strength, fallback in rates:
        preceding = "UNBOUNDED PRECEDING" if span is None else f"{span * 60000} PRECEDING"
        windows[name] = f"PARTITION BY {part} ORDER BY ts RANGE BETWEEN {preceding} AND 1 PRECEDING"
        sums += [f"coalesce(sum(known) OVER {name},0) AS {name}_n",
                 f"coalesce(sum(known_click) OVER {name},0) AS {name}_y"]
        features.append(f"CAST(({name}_y+{strength}*{fallback})/({name}_n+{strength}) AS FLOAT) AS roll_{name}_ctr")
    windows["last_user"] = "PARTITION BY user_id ORDER BY ts RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
    sums += ["max(ts) FILTER (WHERE known_click = 1) OVER last_user AS last_click",
             "max(ts) FILTER (WHERE known = 1 AND known_click = 0) OVER last_user AS last_skip",
             "max(ts) FILTER (WHERE known = 1) OVER last_user AS last_known"]
    features += [f"CAST({name}_n AS INTEGER) AS roll_{name}_count"
                 for name in ("user_3m", "user_15m", "user_60m", "user_3h", "viewer_streamer", "viewer_room")]
    features += ["CAST((ts-last_click)/60000.0 AS FLOAT) AS roll_user_click_minutes",
                 "CAST((ts-last_skip)/60000.0 AS FLOAT) AS roll_user_skip_minutes",
                 "CAST(coalesce(last_click>coalesce(last_skip,-1),false) AS INTEGER) AS roll_last_viewer_clicked"]

    work = os.path.join(DATA, ".rolling_work")
    staged = ROLLING + ".tmp"
    sql = duckdb.connect()
    sql.execute("SET threads=6")
    sql.execute("SET memory_limit='3200MB'")
    sql.execute(f"SET temp_directory={quoted(work)}")
    # only the learning records are known outcomes
    sql.execute(f"""CREATE TEMP TABLE events AS
        SELECT id,user_id,streamer_id,live_id,r_content_category,user_ctr,streamer_ctr,
            CAST(timestamp AS BIGINT) AS ts,
            CAST(split='learn' AS INTEGER) AS known,
            CASE WHEN split='learn' THEN CAST(clicked AS INTEGER) ELSE 0 END AS known_click
        FROM read_csv_auto({quoted(os.path.join(DATA, "kuailive.csv"))}, header=true)""")
    n, known = sql.execute("SELECT count(*),sum(known) FROM events").fetchone()
    window_sql = ", ".join(f"{name} AS ({clause})" for name, clause in windows.items())
    sql.execute(f"CREATE TEMP TABLE prior AS SELECT id,ts,user_ctr,streamer_ctr,{','.join(sums)} "
                f"FROM events WINDOW {window_sql}")
    late, gap = sql.execute("SELECT count(*) FILTER (WHERE last_known>=ts),min(ts-last_known) FROM prior").fetchone()
    if late or gap < 1:
        raise ValueError("A rolling-history feature uses an outcome at or after the timestamp of its exposure.")
    sql.execute(f"COPY (SELECT id,{','.join(features)} FROM prior ORDER BY id) TO {quoted(staged)} "
                "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)")
    rows, unique = sql.execute(f"SELECT count(*),count(DISTINCT id) FROM read_parquet({quoted(staged)})").fetchone()
    sql.close()
    shutil.rmtree(work, ignore_errors=True)
    if not rows == unique == n:
        raise ValueError("The rolling-history table does not have one row per exposure.")
    os.replace(staged, ROLLING)
    print(f"kuailive_rolling: {rows:,} exposures, {known:,} learning outcomes, saved to {ROLLING}")


# ---------------------------------------------------------------------------
# Loading and building
# ---------------------------------------------------------------------------
def load(name):
    return pd.read_csv(os.path.join(DATA, f"{name}.csv"))


def prepare(name):
    os.makedirs(DATA, exist_ok=True)
    if name == "kuailive":
        return build_kuailive()
    if name == "kuailive_rolling":
        return build_kuailive_rolling()
    if name == "bank":
        df = pd.read_csv(os.path.join(RAW, "bank_churn_train.csv"))
        df = df[["id"] + BANK_FEATURES + [BANK_TARGET]].copy()
        df["split"] = _split(df, df[BANK_TARGET])
    elif name == "hct":
        df = pd.read_csv(os.path.join(RAW, "hct_train.csv"))
        df["split"] = _split(df, df["efs"].astype(str) + "_" + df["race_group"].astype(str))
    elif name == "synthetic":
        df = make_synthetic()
        df["split"] = _split(df, df["y"])
    else:
        raise ValueError(name)
    df.to_csv(os.path.join(DATA, f"{name}.csv"), index=False)
    print(name, df.shape, df["split"].value_counts().to_dict())


if __name__ == "__main__":
    for n in sys.argv[1:] or ["bank", "hct", "synthetic", "kuailive", "kuailive_rolling"]:
        prepare(n)

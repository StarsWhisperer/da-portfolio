"""电商用户行为分析：清洗 → 指标 → 漏斗 → RFM/KMeans 分群"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

COLS = ["user_id", "item_id", "category_id", "behavior", "ts"]


def load(path: str) -> pd.DataFrame:
    """读取天池 UserBehavior.csv（无表头）+ 时间戳转换，dtype 压缩降低内存"""
    df = pd.read_csv(
        path,
        header=None,
        names=COLS,
        dtype={"user_id": "int32", "item_id": "int32",
               "category_id": "int32", "behavior": "category"},
    )
    df["dt"] = pd.to_datetime(df["ts"], unit="s")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    df = df.drop_duplicates()
    df = df[(df["dt"] >= "2017-11-25") & (df["dt"] < "2017-12-04")]
    stats = {"原始记录": before, "去重与时间过滤后": len(df), "删除": before - len(df)}
    return df, stats


def funnel(df: pd.DataFrame) -> pd.DataFrame:
    """行为漏斗：同时给出 UV 数（用户数）与行为数，并计算两种转化率"""
    u = df.groupby("behavior", observed=True)["user_id"].nunique()
    c = df.groupby("behavior", observed=True).size()
    pv_uv = int(u.get("pv", 0))
    pv_cnt = int(c.get("pv", 0))
    buy_cnt = int(c.get("buy", 0))
    stages = ["浏览", "收藏", "加购", "购买"]
    keys = ["pv", "fav", "cart", "buy"]
    return pd.DataFrame({
        "环节": stages,
        "用户数": [int(u.get(k, 0)) for k in keys],
        "行为数": [int(c.get(k, 0)) for k in keys],
        "相对浏览转化率": [                          # UV 级：用户数 / 浏览用户数
            1.0 if pv_uv else 0,
            u.get("fav", 0) / pv_uv if pv_uv else 0,
            u.get("cart", 0) / pv_uv if pv_uv else 0,
            u.get("buy", 0) / pv_uv if pv_uv else 0,
        ],
        "行为级转化率": [                           # 行为级：行为数 / 浏览行为数
            1.0 if pv_cnt else 0,
            c.get("fav", 0) / pv_cnt if pv_cnt else 0,
            c.get("cart", 0) / pv_cnt if pv_cnt else 0,
            buy_cnt / pv_cnt if pv_cnt else 0,
        ],
    })


def daily_trend(df: pd.DataFrame) -> pd.Series:
    return df.groupby(df["dt"].dt.date).size()


def rfm_cluster(df: pd.DataFrame, k: int = 4, seed: int = 0):
    """RFM（M 用购买件数近似）+ KMeans 分层"""
    buy = df[df["behavior"] == "buy"]
    if buy.empty:
        return pd.DataFrame(), pd.DataFrame()

    end = df["dt"].max()
    rfm = buy.groupby("user_id").agg(
        R=("dt", lambda s: (end - s.max()).days),
        F=("item_id", "nunique"),
        M=("item_id", "count"),
    )

    if len(rfm) < k:
        rfm["segment"] = "一般用户"
        return rfm, rfm.groupby("segment")[["R", "F", "M"]].mean()

    X = StandardScaler().fit_transform(np.log1p(rfm[["R", "F", "M"]]))
    rfm["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)

    summary = rfm.groupby("cluster")[["R", "F", "M"]].mean()
    score = (summary["F"].rank(ascending=False)
             + summary["M"].rank(ascending=False)
             + summary["R"].rank(ascending=True)) / 3
    order = score.sort_values().index
    labels = ["高价值用户", "潜力用户", "一般用户", "流失风险用户"]
    mapping = {c: labels[i] if i < len(labels) else f"群体{i}" for i, c in enumerate(order)}
    rfm["segment"] = rfm["cluster"].map(mapping)

    seg = (rfm.groupby("segment")
           .agg(用户数=("R", "size"), 平均R=("R", "mean"),
                平均F=("F", "mean"), 平均M=("M", "mean"))
           .round(1)
           .sort_values("用户数", ascending=False))
    return rfm, seg

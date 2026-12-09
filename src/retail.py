"""在线零售经营分析：清洗 → 经营指标 → 帕累托 → 销售额预测"""
import warnings

import numpy as np
import pandas as pd

COLS = ["invoice", "stock", "desc", "qty", "date", "price", "customer", "country"]

# 候选模型：真实数据回测中 (0,1,1)(0,1,1,12) 表现最优，其余为兜底
CANDIDATES = [
    ((0, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 0), (0, 1, 1, 12)),
    ((1, 1, 1), (0, 0, 0, 0)),
]


def load(path: str) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    df = pd.concat([xls.parse(s) for s in xls.sheet_names], ignore_index=True)
    df.columns = COLS
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n0 = len(df)
    df = df.copy()
    df["invoice"] = df["invoice"].astype(str)

    n_ret = int(df["invoice"].str.startswith("C").sum())
    df = df[~df["invoice"].str.startswith("C")]

    n_bad = int(((df["qty"] <= 0) | (df["price"] <= 0)).sum())
    df = df[(df["qty"] > 0) & (df["price"] > 0)]

    n_miss = int(df["customer"].isna().sum())
    df = df.dropna(subset=["customer"])

    df["amount"] = df["qty"] * df["price"]

    stats = {"原始记录": n0, "剔除退货单": n_ret, "剔除负值": n_bad,
             "剔除缺失客户": n_miss, "保留记录": len(df)}
    return df, stats


def kpis(df: pd.DataFrame) -> dict:
    orders = df.groupby("customer")["invoice"].nunique()
    aov = df.groupby("invoice")["amount"].sum().mean()
    return {
        "GMV": float(df["amount"].sum()),
        "订单数": int(df["invoice"].nunique()),
        "客户数": int(df["customer"].nunique()),
        "客单价": float(aov),
        "复购率": float((orders > 1).mean()),
    }


def monthly(df: pd.DataFrame) -> pd.Series:
    s = df.set_index("date")["amount"].resample("ME").sum()
    # 最后一个月数据不完整（未到月末）时剔除，避免预测评估失真
    last_day = df["date"].max()
    if len(s) and last_day.day < 25 and s.index[-1].month == last_day.month:
        s = s.iloc[:-1]
    return s


def pareto(df: pd.DataFrame, dim: str = "stock"):
    """返回排序序列、累计占比、贡献 80% 营收的主体占比"""
    s = df.groupby(dim)["amount"].sum().sort_values(ascending=False)
    cum = s.cumsum() / s.sum()
    share = float((cum <= 0.8).mean())
    return s, cum, share


def _fit_forecast(train: pd.Series, steps: int, order, seasonal_order) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
        )
        res = model.fit(disp=False)
        return np.asarray(res.forecast(steps), dtype=float)


def forecast(df: pd.DataFrame, steps: int = 3):
    """SARIMA 预测月度销售额，返回 (预测表, RMSE, MAPE)。

    自动剔除不完整的最后一个月（数据常在月中截止），
    并在多个候选参数中取回测 RMSE 最小者。
    """
    s = monthly(df)
    if len(s) > 1 and df["date"].max().day < 20:
        s = s.iloc[:-1]          # 去掉不完整月份，避免误差被放大
    if len(s) < 18:
        return None, None, None

    train, test = s[:-steps], s[-steps:]

    best = None
    for order, seasonal_order in CANDIDATES:
        try:
            pred = _fit_forecast(train, len(test), order, seasonal_order)
        except Exception:
            continue
        if pred is None or np.isnan(pred).any():
            continue
        rmse = float(np.sqrt(((pred - test.values) ** 2).mean()))
        if not np.isfinite(rmse):
            continue
        if best is None or rmse < best[1]:
            best = (pred, rmse)

    if best is None:
        return None, None, None

    pred, rmse = best
    mape = float(np.mean(np.abs((pred - test.values) / test.values)) * 100)
    out = pd.DataFrame({"月份": test.index, "真实": test.values, "预测": pred})
    return out, rmse, mape

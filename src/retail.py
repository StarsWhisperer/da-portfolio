"""在线零售经营分析：清洗 → 经营指标 → 帕累托 → 销售额预测"""
import warnings

import numpy as np
import pandas as pd

COLS = ["invoice", "stock", "desc", "qty", "date", "price", "customer", "country"]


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
    return df.set_index("date")["amount"].resample("ME").sum()


def pareto(df: pd.DataFrame, dim: str = "stock"):
    """返回排序序列、累计占比、贡献 80% 营收的主体占比"""
    s = df.groupby(dim)["amount"].sum().sort_values(ascending=False)
    cum = s.cumsum() / s.sum()
    share = float((cum <= 0.8).mean())
    return s, cum, share


def _fit_forecast(train: pd.Series, steps: int, seasonal: bool) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if seasonal:
            model = SARIMAX(
                train, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12),
                enforce_stationarity=False, enforce_invertibility=False,
            )
        else:
            model = SARIMAX(
                train, order=(1, 1, 1),
                enforce_stationarity=False, enforce_invertibility=False,
            )
        res = model.fit(disp=False)
        return np.asarray(res.forecast(steps), dtype=float)


def forecast(df: pd.DataFrame, steps: int = 3):
    """SARIMA 预测月度销售额，返回 (预测表, RMSE)；数据不足或拟合失败返回 (None, None)"""
    s = monthly(df)
    if len(s) < 18:
        return None, None

    train, test = s[:-steps], s[-steps:]
    pred = None
    for seasonal in (True, False):      # 季节模型失败时退回非季节 ARIMA
        try:
            p = _fit_forecast(train, len(test), seasonal)
            if p is not None and not np.isnan(p).any():
                pred = p
                break
        except Exception:
            continue

    if pred is None:
        return None, None

    rmse = float(np.sqrt(((pred - test.values) ** 2).mean()))
    if not np.isfinite(rmse):
        return None, None

    out = pd.DataFrame({"月份": test.index, "真实": test.values, "预测": pred})
    return out, rmse

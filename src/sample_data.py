"""演示用样例数据生成（当 data/ 下没有真实数据时自动启用）。

说明：仅用于让在线 Demo 无需下载 GB 级数据即可运行，
结构与真实数据集完全一致，指标口径也一致。
"""
import numpy as np
import pandas as pd

BEHAVIORS = ["pv", "fav", "cart", "buy"]


def make_taobao(n_users: int = 3000, n_items: int = 800, days: int = 9, seed: int = 42) -> pd.DataFrame:
    """模拟淘宝用户行为日志：user_id, item_id, category_id, behavior, ts"""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2017-11-25")
    rows = []

    def _add(uid, behavior, n):
        for _ in range(n):
            item = int(rng.integers(1, n_items + 1))
            day = int(rng.integers(0, days))
            sec = int(rng.integers(0, 86400))
            ts = int((start + pd.Timedelta(days=day, seconds=sec)).timestamp())
            rows.append((uid, item, item // 10 + 1, behavior, ts))

    for uid in range(1, n_users + 1):
        # 按真实漏斗逐层衰减：浏览 -> 加购 -> 购买
        _add(uid, "pv", int(rng.integers(3, 26)))
        if rng.random() < 0.35:
            _add(uid, "cart", int(rng.integers(1, 5)))
            if rng.random() < 0.30:
                _add(uid, "buy", int(rng.integers(1, 3)))
        if rng.random() < 0.12:
            _add(uid, "fav", int(rng.integers(1, 3)))
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "category_id", "behavior", "ts"])
    df["behavior"] = df["behavior"].astype("category")
    # 制造少量重复，模拟脏数据
    dup = df.sample(frac=0.01, random_state=seed)
    return pd.concat([df, dup], ignore_index=True)


def make_retail(n_invoices: int = 4000, n_products: int = 200,
                n_customers: int = 2000, seed: int = 7) -> pd.DataFrame:
    """模拟在线零售交易：InvoiceNo, StockCode, Description, Quantity,
    InvoiceDate, UnitPrice, CustomerID, Country（含退货单 / 缺失客户）"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2009-12-01", "2011-12-09", freq="D")
    # 11-12 月旺季加权
    w = np.array([1.8 if d.month in (11, 12) else 1.0 for d in dates], dtype=float)
    w /= w.sum()

    rows = []
    for i in range(n_invoices):
        d = dates[int(rng.choice(len(dates), p=w))]
        cust = int(rng.integers(10000, 10000 + n_customers))
        if rng.random() < 0.03:
            cust = np.nan
        is_return = rng.random() < 0.02
        inv = f"C{500000 + i}" if is_return else str(500000 + i)
        # 商品销量服从长尾分布，贴近真实帕累托结构
        pz = 1.0 / np.arange(1, n_products + 1) ** 1.3
        pz /= pz.sum()
        for _ in range(int(rng.integers(1, 6))):
            stock = 1000 + int(rng.choice(n_products, p=pz))
            qty = int(rng.integers(1, 12)) * (-1 if is_return else 1)
            price = round(float(rng.gamma(2, 3)) + 0.5, 2)
            rows.append((inv, stock, f"PRODUCT {stock}", qty,
                         d + pd.Timedelta(hours=int(rng.integers(8, 18))),
                         price, cust, "United Kingdom"))
    return pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                                       "InvoiceDate", "UnitPrice", "CustomerID", "Country"])

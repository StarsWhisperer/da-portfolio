"""数据分析作品集 Demo —— 电商用户行为分析 / 在线零售经营分析

运行：streamlit run app.py
数据：把真实数据放到 data/ 下即自动切换；否则使用内置样例数据。
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import retail, taobao
from src.sample_data import make_retail, make_taobao

ROOT = Path(__file__).parent
DATA = ROOT / "data"

st.set_page_config(page_title="林雨涵｜数据分析作品集", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="正在加载数据…")
def load_taobao():
    path = DATA / "UserBehavior.csv"
    if path.exists():
        df = taobao.load(str(path))
        source = "真实数据（天池 UserBehavior，采样子集约 150 万行）"
    else:
        df = make_taobao()
        df["dt"] = pd.to_datetime(df["ts"], unit="s")
        source = "内置样例数据（结构与天池一致）"
    df, stats = taobao.clean(df)
    return df, stats, source


@st.cache_data(show_spinner="正在加载数据…")
def load_retail():
    path = DATA / "online_retail_II.xlsx"
    if path.exists():
        df = retail.load(str(path))
        source = "真实数据（UCI Online Retail II）"
    else:
        df = make_retail()
        df.columns = retail.COLS
        source = "内置样例数据（结构与 UCI 一致）"
    df, stats = retail.clean(df)
    return df, stats, source


def render_taobao():
    df, stats, source = load_taobao()
    st.caption(f"数据来源：{source}")
    st.caption(
        "清洗：" f"原始 {stats['原始记录']:,} 条 → 保留 {stats['去重与时间过滤后']:,} 条"
        f"（删除重复/越界 {stats['删除']:,} 条）"
    )

    f = taobao.funnel(df)
    buy_rate = f.loc[f["环节"] == "购买", "相对浏览转化率"].iloc[0]
    cart_rate = f.loc[f["环节"] == "加购", "相对浏览转化率"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("行为记录", f"{len(df):,}")
    c2.metric("浏览用户 UV", f"{int(f.loc[0, '用户数']):,}")
    c3.metric("加购率", f"{cart_rate:.1%}")
    c4.metric("购买转化率", f"{buy_rate:.2%}")

    left, right = st.columns([1, 1])
    with left:
        fig = go.Figure(go.Funnel(
            y=f["环节"], x=f["用户数"],
            textinfo="value+percent initial",
            marker={"color": ["#1F4E79", "#3C6E9F", "#6C9BC7", "#A8C6E0"]},
        ))
        fig.update_layout(title="用户行为转化漏斗", height=380,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    with right:
        trend = taobao.daily_trend(df)
        fig = px.line(x=trend.index, y=trend.values, labels={"x": "日期", "y": "行为量"})
        fig.update_layout(title="日活跃行为趋势", height=380,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("用户价值分层（RFM + KMeans）")
    rfm, seg = taobao.rfm_cluster(df)
    if seg.empty:
        st.info("样本中暂无购买行为，无法分层。")
        return

    a, b = st.columns([1, 1])
    with a:
        fig = px.bar(seg.reset_index(), x="segment", y="用户数", color="segment",
                     text="用户数", color_discrete_sequence=px.colors.sequential.Blues_r)
        fig.update_layout(title="各价值群体规模", showlegend=False, height=340,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.dataframe(seg, width="stretch", height=340)


def render_retail():
    df, stats, source = load_retail()
    st.caption(f"数据来源：{source}")
    st.caption("清洗：" + " / ".join(f"{k} {v:,}" for k, v in stats.items()))

    k = retail.kpis(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GMV", f"£{k['GMV']:,.0f}")
    c2.metric("订单数", f"{k['订单数']:,}")
    c3.metric("客单价", f"£{k['客单价']:,.1f}")
    c4.metric("复购率", f"{k['复购率']:.1%}")

    m = retail.monthly(df)
    fig = px.line(x=m.index, y=m.values, labels={"x": "月份", "y": "销售额（£）"})
    fig.update_layout(title="月度销售额趋势", height=360,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns([1, 1])
    with left:
        s, cum, share = retail.pareto(df, "stock")
        top = s.head(60)
        fig = go.Figure()
        fig.add_bar(x=list(range(1, len(top) + 1)), y=top.values,
                    name="销售额", marker_color="#1F4E79")
        fig.add_scatter(x=list(range(1, len(top) + 1)),
                        y=(top.cumsum() / s.sum()).values * 100,
                        name="累计占比", yaxis="y2", line=dict(color="#E07B39"))
        fig.update_layout(
            title=f"商品帕累托分析（前 {share:.0%} SKU 贡献约 80% 营收）",
            yaxis=dict(title="销售额（£）"),
            yaxis2=dict(title="累计占比 %", overlaying="y", side="right", range=[0, 105]),
            height=360, margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        top10 = s.head(10).reset_index()
        top10.columns = ["StockCode", "销售额"]
        fig = px.bar(top10, x="销售额", y="StockCode", orientation="h",
                     color="销售额", color_continuous_scale="Blues")
        fig.update_layout(title="销售额 Top 10 商品", height=360, showlegend=False,
                          yaxis=dict(autorange="reversed"),
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("销售额预测（SARIMA）")
    out, rmse, mape = retail.forecast(df)
    if out is None:
        st.info("数据不足 18 个月或拟合失败，暂不展示预测结果。")
    else:
        st.caption(f"回测 RMSE = £{rmse:,.0f}　MAPE = {mape:.1f}%")
        fig = go.Figure()
        fig.add_scatter(x=m.index, y=m.values, name="历史", line=dict(color="#1F4E79"))
        fig.add_scatter(x=out["月份"], y=out["真实"], name="真实（测试段）",
                        line=dict(color="#2E7D32"))
        fig.add_scatter(x=out["月份"], y=out["预测"], name="预测",
                        line=dict(color="#C62828", dash="dash"))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(out.assign(真实=out["真实"].round(2), 预测=out["预测"].round(2)), width="stretch")


st.title("数据分析作品集")
st.caption("林雨涵 · 华中科技大学 大数据管理与应用 · 求职意向：数据分析")

project = st.sidebar.radio("选择项目", ["电商用户行为分析", "在线零售经营分析"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**数据说明**\n\n"
    "- 未放置真实数据时，使用内置样例数据演示完整分析流程\n"
    "- 将 `UserBehavior.csv` / `online_retail_II.xlsx` 放入 `data/` 即自动切换真实数据\n"
    "- 代码：[GitHub 仓库](https://github.com/StarsWhisperer/da-portfolio)"
)

if project == "电商用户行为分析":
    render_taobao()
else:
    render_retail()

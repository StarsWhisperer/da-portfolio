# 数据分析作品集 · 两个端到端项目

流媒体演示：Streamlit 交互式看板，覆盖「数据清洗 → 指标体系 → 建模分析 → 可视化」全流程。

| 项目 | 数据源 | 方法 | 产出 |
|---|---|---|---|
| 电商用户行为分析与转化提升 | 阿里天池 UserBehavior（约 1 亿条） | 行为漏斗、RFM、KMeans | 转化漏斗、用户分层、运营策略 |
| 在线零售经营分析与销售预测 | UCI Online Retail II（约 107 万条） | 经营指标、帕累托、关联规则、SARIMA | 营收趋势、商品结构、预测 |

## 在线演示

**Streamlit 在线看板**：<https://da-portfolio-buysslxxevj9vm2f8tr8gj.streamlit.app>

代码仓库：<https://github.com/StarsWhisperer/da-portfolio>

未放置真实数据时，应用使用内置样例数据（结构与真实数据一致），可直接在线体验完整分析流程。

## 本地运行

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

浏览器打开 <http://localhost:8501>。

## 使用真实数据（可选）

把数据文件放到 `data/` 目录，应用会自动识别并切换：

- `data/UserBehavior.csv`（天池，无表头，约 3.4 GB）
- `data/online_retail_II.xlsx`（UCI，43.5 MB）

数据下载地址见 [data/README.md](data/README.md)。

## 项目结构

```
da-portfolio/
├── app.py                 # Streamlit 入口（两个项目切换）
├── requirements.txt
├── data/                  # 数据目录（不入库）
└── src/
    ├── taobao.py          # 电商行为：清洗、漏斗、RFM + KMeans
    ├── retail.py          # 零售经营：清洗、指标、帕累托、SARIMA
    └── sample_data.py     # 样例数据生成（Demo 用）
```

## 关键实现说明

- **亿级数据内存优化**：读取时指定 `dtype`（int32 / category），必要时分块读取
- **口径先行**：漏斗按去重用户数计算；零售端先剔除退货单（InvoiceNo 以 `C` 开头）、负数量/负单价与缺失客户
- **RFM 的 M 为购买件数**：原数据无交易金额，属于常见替代口径
- **SARIMA 回测**：留出最后 3 个月做测试集，用 RMSE 评估

## 部署到 Streamlit Community Cloud

1. 把本仓库推到 GitHub（公开仓库）
2. 打开 <https://share.streamlit.io>，用 GitHub 登录
3. New app → 选择仓库 → Main file path 填 `app.py` → Deploy
4. 部署完成后复制应用链接

## 作者

林雨涵 · 华中科技大学 大数据管理与应用

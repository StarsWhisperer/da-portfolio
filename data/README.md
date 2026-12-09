# 数据文件说明

仓库内已包含可直接运行的真实数据（采样子集）：

| 文件名 | 来源 | 大小 | 说明 |
|---|---|---|---|
| `UserBehavior.csv` | [天池 UserBehavior](https://tianchi.aliyun.com/dataset/649) | 约 52 MB | 淘宝用户行为日志，从 1 亿行中随机采样 150 万行，无表头 |
| `online_retail_II.xlsx` | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | 43.5 MB | 英国在线零售交易，两个 sheet，完整数据 |

如需使用完整淘宝数据（约 3.4 GB / 1 亿行），可从天池下载后覆盖本文件，
`app.py` 会自动加载（需确保机器内存充足）。

未放置数据时，`app.py` 会自动使用 `src/sample_data.py` 生成的样例数据。

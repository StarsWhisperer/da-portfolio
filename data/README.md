# 数据文件说明

本目录不提交数据文件（见 `.gitignore`），需自行下载后放入：

| 文件名 | 来源 | 大小 | 说明 |
|---|---|---|---|
| `UserBehavior.csv` | [天池 UserBehavior](https://tianchi.aliyun.com/dataset/649) | 约 3.4 GB | 淘宝用户行为日志，无表头，注册后免费下载 |
| `online_retail_II.xlsx` | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | 43.5 MB | 英国在线零售交易，两个 sheet |

未放置数据时，`app.py` 会自动使用 `src/sample_data.py` 生成的样例数据，
保证在线 Demo 可直接访问。

> 云端部署（Streamlit Community Cloud）建议不放真实数据，
> 3.4 GB 的 CSV 会超出免费实例的内存与仓库限制。

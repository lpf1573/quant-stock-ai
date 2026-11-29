# Quant Stock AI

A 股量化研究与可视化项目，包含科创板 688 行情更新、模型训练、信号生成、历史复盘和 Streamlit 网页终端。

## 换电脑运行

```bash
git clone https://github.com/lpf1573/quant-stock-ai.git
cd quant-stock-ai
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Windows 激活虚拟环境：

```powershell
.venv\Scripts\activate
```

## 更新最新交易日数据

交易日收盘且 BaoStock 发布数据后运行：

```bash
source .venv/bin/activate
python auto_update_when_baostock_ready.py --once --start-hour 0 --end-hour 23
```

周末或补历史交易日时指定日期：

```bash
python auto_update_when_baostock_ready.py --once --date 2026-11-27 --start-hour 0 --end-hour 23
```

完整环境与 macOS 自动更新配置见 [SETUP.md](SETUP.md)。

## 主要输出

- `output/a_share_labeled_dataset_with_auto_manual_label.csv`：688 行情与特征数据集
- `output/latest_stock_signals.csv`：最新模型信号
- `output/yaogu_model_v3_signals.csv`：妖股模型扫描结果
- `history/daily_signals/`：每日预测存档

本项目仅用于研究，不构成投资建议。

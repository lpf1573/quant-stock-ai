# 环境配置

本仓库不要依赖已经存在的 `bin/`、`lib/` 虚拟环境目录；换电脑后应重新创建 Python 环境。

## 推荐配置

- macOS
- Python 3.10.x
- Git

## 首次拉取后

```bash
git clone <repo-url> stockenv
cd stockenv
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果没有 `python3.10`，先安装：

```bash
brew install python@3.10
```

## 启动网页

```bash
source .venv/bin/activate
streamlit run app.py
```

## 手动跑一次每日更新

```bash
source .venv/bin/activate
python auto_update_when_baostock_ready.py --once --start-hour 0 --end-hour 23
```

周末补最近交易日时指定日期：

```bash
python auto_update_when_baostock_ready.py --once --date 2026-11-27 --start-hour 0 --end-hour 23
```

## 安装本机自动更新

自动更新是 macOS LaunchAgent，本机安装一次即可：

```bash
./install_auto_update_launchd.sh
```

安装后会每天 12:00 到 23:00 每小时检查一次 BaoStock 今日数据；检测到可用后会更新数据、刷新网页输出并做本地 Git 快照。

## 注意

- 换电脑后不能假设直接 `pull` 就能运行，因为虚拟环境、LaunchAgent、部分本地缓存都属于本机状态。
- `output/`、`history/`、`reports/` 里的数据文件如果已经提交，`pull` 后可以直接看到最新快照；但要继续每日更新，仍然需要安装依赖并配置自动任务。

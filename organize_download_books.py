#!/usr/bin/env python3
"""
Create or apply a categorized organization plan for book-like files in ~/Downloads.

Default mode is dry-run. It writes a CSV plan and prints a category summary.
Use --apply to move files into ~/Downloads/Books/<category>/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


DOWNLOADS = Path.home() / "Downloads"
TARGET_ROOT = DOWNLOADS / "Books"
PLAN_PATH = Path("output") / "downloads_book_organize_plan.csv"

BOOK_EXTS = {".pdf", ".epub", ".mobi", ".azw3", ".djvu", ".doc", ".docx"}

SKIP_DIR_NAMES = {
    "Books",
    "NetworkMiner_3-0",
    "AppCleaner.app",
    "Sketch.app",
    "Adobe Acrobat DC 2021 x32 SP",
    "volume_backup",
}

SKIP_KEYWORDS = [
    "tax",
    "return package",
    "reskontra",
    "resume",
    "简历",
    "对账单",
    "沪港通",
    "深港通",
    "proton-recovery",
    "recovery-kit",
    "student_handbook",
    "new_student_handbook",
    "docusign",
    "komplettering",
    "gotkl",
    "hetty",
    "scan__",
    "sa230",
    "fish",
    "鱼竿",
]

CATEGORIES = [
    ("01_量化投资金融", ["量化", "交易", "股票", "基金", "投资", "market microstructure", "backtrader", "波动率", "期权", "金融", "价值", "置身事内", "经济"]),
    ("02_编程计算机", ["python", "java", "linux", "android", "算法", "数据结构", "计算机", "编程", "程序", "网络", "数据库", "正则", "c语言", "c和", "c++", "assembly", "汇编", "git", "web", "css", "php", "mysql", "malware", "病毒", "木马", "architecture", "ai agents", "llm", "large language models", "kernel methods", "deep learning", "神经网络", "人工智能", "excel"]),
    ("03_数学", ["数学", "微积分", "线性代数", "离散", "概率", "统计", "复分析", "实分析", "数学分析", "吉米多维奇", "陶哲轩", "普林斯顿数学", "几何", "hilbert", "problem solving"]),
    ("04_物理科学", ["物理", "量子", "相对论", "力学", "电动力学", "宇宙", "时间简史", "费曼", "费恩曼", "霍金", "波动", "fundamentals_of_physics", "引力波", "细胞", "生命史", "dk博物", "科学史", "american scientist", "carcinomas", "liver"]),
    ("05_文学小说", ["小说", "世界", "百年孤独", "平凡的世界", "人世间", "人生海海", "活着", "月亮和六便士", "老人与海", "鼠疫", "悉达多", "瓦尔登湖", "青鸟", "古都", "张爱玲", "林徽因", "梁晓声", "麦家", "余华", "马尔克斯", "川端康成", "莫言", "江南三部曲", "额尔古纳河右岸"]),
    ("06_历史传记文化", ["历史", "传", "明朝", "大秦帝国", "资治通鉴", "邓小平", "曾国藩", "李鸿章", "张居正", "富兰克林", "乔布斯", "杨振宁", "半小时漫画中国史", "戴建业", "论语", "孟子", "中国传统文化", "欧洲经济史", "丝绸之路", "矿产"]),
    ("07_哲学心理社科", ["哲学", "心理", "社会契约", "理想国", "苏菲", "沉思录", "尼采", "叔本华", "苏格拉底", "乌合之众", "亲密关系", "被討厭的勇氣", "深度工作", "flow", "专注", "專注", "浅薄", "shallows", "concentration", "行为", "现代性", "two bits", "free software"]),
    ("08_管理商业成长", ["management", "ceo", "格鲁夫", "high output", "财富思维", "副业", "向前一步", "故事力", "超越好奇", "颠覆者", "周鸿祎", "从报表看企业", "质量", "经理人"]),
    ("09_语言学习", ["swedish", "rivstart", "grammar", "英语", "许渊冲"]),
    ("10_健康生活装修", ["装修", "电工", "水电", "风水", "健身", "肠道", "腸胃", "中药", "中医", "经络", "蔬果汁", "免疫力", "cookbook"]),
    ("11_考试教育资料", ["高考", "分数", "录取线", "成绩", "课件", "讲义", "习题", "答案", "mooc", "慕课", "scratch", "小学", "高中"]),
]


def should_skip(path: Path) -> bool:
    parts = set(path.relative_to(DOWNLOADS).parts[:-1])
    if parts & SKIP_DIR_NAMES:
        return True
    text = path.name.lower()
    return any(k in text for k in SKIP_KEYWORDS)


def classify(path: Path) -> str:
    text = str(path.relative_to(DOWNLOADS)).lower()
    for category, keywords in CATEGORIES:
        if any(keyword.lower() in text for keyword in keywords):
            return category
    return "99_未分类书籍"


def unique_target(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    i = 2
    while True:
        candidate = parent / f"{stem} ({i}){suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def collect_plan() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(DOWNLOADS.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in BOOK_EXTS:
            continue
        if TARGET_ROOT in path.parents:
            continue
        if should_skip(path):
            continue
        category = classify(path)
        target = TARGET_ROOT / category / path.name
        rows.append(
            {
                "category": category,
                "source": str(path),
                "target": str(target),
                "extension": path.suffix.lower(),
            }
        )
    return rows


def write_plan(rows: list[dict[str, str]]) -> None:
    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PLAN_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "source", "target", "extension"])
        writer.writeheader()
        writer.writerows(rows)


def apply_plan(rows: list[dict[str, str]]) -> int:
    moved = 0
    for row in rows:
        source = Path(row["source"])
        if not source.exists():
            continue
        target = unique_target(Path(row["target"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        moved += 1
    return moved


def print_summary(rows: list[dict[str, str]]) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(f"候选书籍文件: {len(rows)}")
    for category, count in sorted(counts.items()):
        print(f"{category}: {count}")
    print(f"整理清单: {PLAN_PATH.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Move files according to the generated plan.")
    args = parser.parse_args()

    rows = collect_plan()
    write_plan(rows)
    print_summary(rows)
    if args.apply:
        moved = apply_plan(rows)
        print(f"已移动: {moved}")
    else:
        print("当前是 dry-run，未移动任何文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

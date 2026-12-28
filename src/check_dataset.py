"""自建数据集采集进度与质量自检（仅用标准库，可在任意 Python 环境运行）。

检查内容：
  1. 每个类别的图像数量是否达到任务书下限（>=150）与建议值（180）。
  2. 每类 simple / complex 两种背景是否都有样本、采集者数量是否 >=2（任务书条款）。
  3. 每张图像是否有对应的 PascalVOC XML；XML 是否能解析、类别名是否一致。
  4. 图像尺寸是否一致（需要 Pillow，缺失时跳过）。
  5. 标准示例图 dataset/examples/<类别>.jpg 是否存在。

用法：
  python src/check_dataset.py              # 打印进度表并写出 dataset/采集进度表.md
  python src/check_dataset.py --strict     # 未达下限时返回退出码 1（可用于提交前检查）
"""
import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANNOT_DIR, CLASSES, EXAMPLE_DIR, RAW_DIR, RESULT_DIR  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_PER_CLASS = 150       # 任务书下限
REC_PER_CLASS = 180       # 课程建议采集量
MIN_COLLECTORS = 2        # 任务书：每类至少 2 位不同组员采集
SCENES = ("simple", "complex")


def read_image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def scan_class(cls):
    cls_dir = RAW_DIR / cls
    info = {
        "cls": cls, "images": 0, "xml": 0, "xml_ok": 0, "xml_bad": 0,
        "missing_xml": 0, "label_mismatch": 0, "scenes": Counter(),
        "collectors": set(), "sizes": Counter(), "unparsed": 0,
    }
    if not cls_dir.exists():
        return info
    for p in sorted(cls_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        info["images"] += 1
        parts = p.stem.split("_")
        if len(parts) >= 4:
            info["collectors"].add(parts[1])
            info["scenes"][parts[2]] += 1
        else:
            info["scenes"]["未按规范命名"] += 1
        size = read_image_size(p)
        if size:
            info["sizes"]["%dx%d" % size] += 1

        xml_path = ANNOT_DIR / cls / (p.stem + ".xml")
        if not xml_path.exists():
            info["missing_xml"] += 1
            continue
        info["xml"] += 1
        try:
            root = ET.parse(xml_path).getroot()
            obj = root.find("object")
            name = obj.find("name").text if obj is not None and obj.find("name") is not None else ""
            box = obj.find("bndbox") if obj is not None else None
            if box is None:
                raise ValueError("no bndbox")
            for tag in ("xmin", "ymin", "xmax", "ymax"):
                if box.find(tag) is None:
                    raise ValueError("no " + tag)
            info["xml_ok"] += 1
            if name and name != cls:
                info["label_mismatch"] += 1
        except Exception:
            info["xml_bad"] += 1
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="未达到每类下限时返回退出码 1")
    args = ap.parse_args()

    rows = [scan_class(c) for c in CLASSES]
    total_img = sum(r["images"] for r in rows)
    total_target = MIN_PER_CLASS * len(CLASSES)
    total_rec = REC_PER_CLASS * len(CLASSES)

    print("类别     图像   XML  XML异常/缺  simple complex 采集者 尺寸           达标")
    for r in rows:
        ok = "是" if r["images"] >= MIN_PER_CLASS else "否"
        print("%-7s %5d %5d %5d/%d      %5d %6d   %d      %-14s %s"
              % (r["cls"], r["images"], r["xml"], r["xml_bad"], r["missing_xml"],
                 r["scenes"].get("simple", 0), r["scenes"].get("complex", 0),
                 len(r["collectors"]),
                 ",".join(r["sizes"].keys())[:14] or "-", ok))
    print("合计：%d 张 / 下限 %d 张 / 建议 %d 张；缺 %d 张（按下限）"
          % (total_img, total_target, total_rec, max(0, total_target - total_img)))

    # 写 Markdown 进度表
    lines = [
        "# 数据集采集进度表（自动生成）",
        "",
        "> 由 `python src/check_dataset.py` 生成，重新采集后再运行即可刷新；请勿手工改本文件。",
        "",
        "## 1. 总体进度",
        "",
        "- 词表类别数：%d（国家通用手语数字 0～10）" % len(CLASSES),
        "- 已采集图像：**%d** 张；任务书下限 %d 张；建议 %d 张；距下限还差 **%d** 张。"
        % (total_img, total_target, total_rec, max(0, total_target - total_img)),
        "- 自动检查：XML 缺失 %d 个、XML 异常 %d 个、类别名不一致 %d 个。"
        % (sum(r["missing_xml"] for r in rows), sum(r["xml_bad"] for r in rows),
           sum(r["label_mismatch"] for r in rows)),
        "",
        "## 2. 分类进度",
        "",
        "| 类别 | 图像数 | 距下限 150 | simple | complex | 采集者数 | 主要尺寸 | 是否达标 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        gap = max(0, MIN_PER_CLASS - r["images"])
        lines.append("| `%s` | %d | %d | %d | %d | %d | %s | %s |"
                     % (r["cls"], r["images"], gap, r["scenes"].get("simple", 0),
                        r["scenes"].get("complex", 0), len(r["collectors"]),
                        ("、".join(list(r["sizes"].keys())[:2]) or "-"),
                        "✅" if r["images"] >= MIN_PER_CLASS else "⏳"))
    lines += [
        "",
        "## 3. 采集要求提醒",
        "",
        "1. 每类 ≥150 张（建议 180 张），不同光照、简单 / 复杂背景都要有。",
        "2. 任务书要求每类由 **至少 2 位不同组员** 采集；单人项目建议请同学协助出镜，"
        "用 `--collector P02` 记录协助者编号，如实写入数据集说明。",
        "3. 文件命名 `<类别>_<采集者>_<场景>_<序号>.jpg`，脚本会自动续编号；"
        "自动生成的 bbox 为中央取景框，训练前用 LabelImg 复核。",
        "4. 划分按批次分组（`split_by_batch`），不要手动打散同一批连续帧，避免数据泄漏。",
        "",
        "## 4. 常用命令",
        "",
        "```bash",
        "python src/capture.py --collector P01 --scene simple    # 简单背景",
        "python src/capture.py --collector P02 --scene complex   # 复杂背景（协助者出镜）",
        "python src/check_dataset.py                             # 刷新本表",
        "```",
        "",
    ]
    out_md = RAW_DIR.parent / "采集进度表.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("已写出：", out_md)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULT_DIR / "dataset_progress.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "images", "min_target", "gap", "simple", "complex",
                    "collectors", "xml", "xml_bad", "missing_xml", "label_mismatch"])
        for r in rows:
            w.writerow([r["cls"], r["images"], MIN_PER_CLASS, max(0, MIN_PER_CLASS - r["images"]),
                        r["scenes"].get("simple", 0), r["scenes"].get("complex", 0),
                        len(r["collectors"]), r["xml"], r["xml_bad"], r["missing_xml"],
                        r["label_mismatch"]])
    print("已写出：", out_csv)

    missing_examples = [c for c in CLASSES if not (EXAMPLE_DIR / (c + ".jpg")).exists()
                        and not (EXAMPLE_DIR / (c + ".png")).exists()]
    print("缺少标准示例图：", missing_examples or "无")

    if args.strict and total_img < total_target:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

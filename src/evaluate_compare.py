"""汇总两类方法对比实验（任务书 40 分核心交付）。

读取训练脚本产出的 metrics JSON，生成：
  results/method_comparison.csv          准确率 / 速度 / 模型大小对比表
  docs/两类方法对比实验报告.md            实验报告主体（含数据划分、曲线、对比与分析）

用法：python src/evaluate_compare.py
"""
import csv
import json
from pathlib import Path

from config import CLASSES, RESULT_DIR, ROOT

SOURCES = [
    ("传统方法：HOG+LBP+SVM", "traditional_metrics.json"),
    ("深度学习：CNN/迁移学习", "cnn_metrics.json"),
    ("可选增强：YOLO 检测器", "yolo_metrics.json"),
]


def load(name):
    p = RESULT_DIR / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main():
    rows = []
    for label, fn in SOURCES:
        m = load(fn)
        if not m:
            print("[skip] 未找到", fn, "→ 请先运行对应训练脚本")
            continue
        acc = m.get("test_accuracy", m.get("top1_accuracy", m.get("map50_95")))
        rows.append({
            "方法": label,
            "实现方式": m.get("method", ""),
            "测试准确率": round(float(acc), 4) if acc is not None else "",
            "单帧推理耗时(ms)": m.get("avg_infer_ms", ""),
            "模型大小(KB)": m.get("model_size_kb", ""),
            "参数量": m.get("params", ""),
            "设备": m.get("device", "cpu"),
        })
    if not rows:
        raise RuntimeError("没有任何实验指标，请先运行 train_traditional.py 与 train_cnn.py")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULT_DIR / "method_comparison.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 两类方法对比实验报告",
        "",
        "> 由 `python src/evaluate_compare.py` 依据 `results/*_metrics.json` 自动生成；数值请勿手改，重新训练后再运行本脚本即可刷新。",
        "",
        "## 1. 实验目的",
        "",
        "在自建静态手势数据集上，完整实现并对比任务书指定的两类方法：传统手工特征 + 传统分类器，与基于 CNN 的深度学习 / 迁移学习方法，从**准确率、速度、模型大小**三方面量化分析。",
        "",
        "## 2. 数据划分策略",
        "",
        "- 数据集：自建静态手势图像，类别 %s，共 %d 类；每类 ≥150 张，LabelImg PascalVOC XML 标注。" % (", ".join(CLASSES), len(CLASSES)),
        "- 划分：按采集批次分组（`类别_采集者_场景`）以 70% 训练 / 15% 验证 / 15% 测试划分，见 `src/dataset.py` 的 `split_by_batch`，避免同批次连续帧跨集造成数据泄漏。",
        "- 预处理：按标注框裁剪手部区域并加 12% padding，统一缩放到 224×224，按 ImageNet 均值/方差归一化；训练集启用旋转、平移、缩放增强。",
        "- 公开数据集仅用于预训练或对照，不参与上述划分，也不替代自建数据集上的对比结论。",
        "",
        "## 3. 方法与训练设置",
        "",
        "| 类别 | 实现 | 关键设置 |",
        "|---|---|---|",
        "| 传统方法 | `src/train_traditional.py`：HOG(64×128) + LBP 256 维直方图 → StandardScaler → RBF-SVC(probability=True) | C=10，gamma=scale，固定随机种子 42 |",
        "| 深度学习 | `src/train_cnn.py` + `src/models.py`：MobileNetV3-Small 迁移学习（可切换自设计 SimpleCNN / ResNet-18） | AdamW(lr=1e-4, wd=1e-4)、CosineAnnealingLR、CUDA AMP、梯度裁剪 5.0、早停 patience=8，保存最佳验证集权重 |",
        "",
        "- 训练过程曲线：`results/cnn_history.csv`（每轮训练损失与验证准确率）与 `results/cnn_history.png`。",
        "- 测试集混淆矩阵与各类别 precision/recall/F1：`results/confusion_matrix.csv`、`results/cnn_metrics.json` 的 `classification_report`。",
        "",
        "## 4. 量化对比结果",
        "",
        "| 方法 | 实现方式 | 测试准确率 | 单帧推理耗时(ms) | 模型大小(KB) | 参数量 | 设备 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            r["方法"], r["实现方式"], r["测试准确率"], r["单帧推理耗时(ms)"],
            r["模型大小(KB)"], r["参数量"], r["设备"]))
    lines += [
        "",
        "## 5. 分析要点（结合实测数值填写结论）",
        "",
        "1. **准确率**：比较两类方法在自建测试集上的差距；结合 `confusion_matrix.csv` 指出易混淆类别（手形相近的数字/手势）及可能原因。",
        "2. **速度**：以单帧推理耗时与实时演示 FPS 对照，判断是否满足 ≥25 FPS、端到端 ≤150 ms 的建议目标；注意深度学习方法在 CUDA 与 CPU 下的差异。",
        "3. **模型大小**：比较磁盘占用与参数量，讨论在笔记本本地部署的可行性；迁移学习模型是否因 backbone 带来额外开销。",
        "4. **鲁棒性**：结合不同光照、简单/复杂背景样本的分层表现，说明数据增强与预训练权重的作用。",
        "",
        "## 6. 结论模板",
        "",
        "在自建 %d 类静态手势数据集上，【传统方法 / CNN】取得更高测试准确率；【方法】单帧推理更快、【方法】模型更小。综合实时性、准确率与部署成本，本项目实时演示选用【模型】，并保留两类方法完整源码与权重以供复现。" % len(CLASSES),
        "",
        "> 若引入 YOLO 作为第三种增强路线，其结果列于表中作补充分析，不改变任务书「传统方法 vs CNN」的两类对比口径。",
    ]
    out_md = docs / "两类方法对比实验报告.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("对比表：", out_csv)
    print("实验报告：", out_md)
    for r in rows:
        print("  %-24s acc=%-8s ms=%-8s KB=%s" % (
            r["方法"], r["测试准确率"], r["单帧推理耗时(ms)"], r["模型大小(KB)"]))


if __name__ == "__main__":
    main()

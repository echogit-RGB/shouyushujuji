"""把自建数据集（LabelImg PascalVOC XML）转换为 YOLO 检测格式（可选路线）。

输出：
  dataset/yolo/images/{train,val,test}/   图像副本
  dataset/yolo/labels/{train,val,test}/   YOLO txt：cls cx cy w h（归一化）
  dataset/yolo/data.yaml                  Ultralytics 数据集配置

类别即 6 个手势（ONE/TWO/THREE/OK/VICTORY/STOP），bbox 即 LabelImg 标注的手部框，
训练出的 YOLO 检测器可一步输出「手部框 + 手势类别 + 置信度」。

用法：python src/voc_to_yolo.py
"""
import shutil
from pathlib import Path

from PIL import Image

from config import CLASSES, DATASET_ROOT
from dataset import collect_samples, read_bbox, split_by_batch

YOLO_ROOT = DATASET_ROOT / "yolo"


def convert_split(name, samples):
    img_dir = YOLO_ROOT / "images" / name
    lbl_dir = YOLO_ROOT / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n_box, n_full = 0, 0
    for img_path, xml_path, label_idx, cls, _ in samples:
        out_img = img_dir / img_path.name
        shutil.copy2(img_path, out_img)
        with Image.open(img_path) as im:
            w, h = im.size
        box = read_bbox(xml_path)
        if box:
            x1, y1, x2, y2 = box
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            n_box += 1
        else:
            # 无标注框时退化为整图，并在报告中说明
            cx, cy, bw, bh = 0.5, 0.5, 1.0, 1.0
            n_full += 1
        (lbl_dir / (img_path.stem + ".txt")).write_text(
            "%d %.6f %.6f %.6f %.6f\n" % (label_idx, cx, cy, bw, bh), encoding="utf-8")
    print("%-6s images=%d  有手部框=%d  整图兜底=%d" % (name, len(samples), n_box, n_full))


def main():
    samples = collect_samples(classes=CLASSES)
    if len(samples) < 10:
        raise RuntimeError("自建样本不足，请先采集并标注")
    train, val, test = split_by_batch(samples)
    for name, part in (("train", train), ("val", val), ("test", test)):
        convert_split(name, part)

    cfg = (
        "# 由 src/voc_to_yolo.py 生成，供 Ultralytics YOLO 训练使用\n"
        "path: %s\n" % YOLO_ROOT.as_posix()
        + "train: images/train\nval: images/val\ntest: images/test\n"
        + "names:\n" + "".join("  %d: %s\n" % (i, c) for i, c in enumerate(CLASSES))
    )
    (YOLO_ROOT / "data.yaml").write_text(cfg, encoding="utf-8")
    print("已生成", YOLO_ROOT / "data.yaml")
    print("下一步：python src/train_yolo.py --epochs 50")


if __name__ == "__main__":
    main()

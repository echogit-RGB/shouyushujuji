"""摄像头采集自建静态手势样本，并同步生成 PascalVOC XML 手部框标签。

用法：
  python src/capture.py --collector P01 --scene simple
  数字键 1~9 / 0 选第 1~10 类，- 选第 11 类；a / d 循环切换类别
  空格保存当前帧，q 退出。

说明：
- 同一（类别, 采集者, 场景）组合重启后会自动续编号，不会覆盖已有图像。
- 自动生成的 bbox 为画面中央取景框，可用 LabelImg 打开复核或修正。
"""
import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

from config import ANNOT_DIR, CAMERA_ID, CAPTURE_SIZE, CLASSES, RAW_DIR


def save_voc_xml(xml_path, filename, width, height, box, class_name):
    x1, y1, x2, y2 = box
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    obj = ET.SubElement(root, "object")
    ET.SubElement(obj, "name").text = class_name
    ET.SubElement(obj, "difficult").text = "0"
    bnd = ET.SubElement(obj, "bndbox")
    for tag, val in zip(("xmin", "ymin", "xmax", "ymax"), box):
        ET.SubElement(bnd, tag).text = str(val)
    Path(xml_path).parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)


def next_index(cls, collector, scene):
    """续编号：扫描已有文件，返回该 (类别, 采集者, 场景) 的下一个序号。"""
    prefix = "%s_%s_%s_" % (cls, collector, scene)
    cls_dir = RAW_DIR / cls
    if not cls_dir.exists():
        return 1
    best = 0
    for p in cls_dir.iterdir():
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or not p.stem.startswith(prefix):
            continue
        tail = p.stem[len(prefix):]
        if tail.isdigit():
            best = max(best, int(tail))
    return best + 1


def select_class(key, selected, n):
    """把按键映射为类别下标：1~9 -> 0~8，0 -> 9，- -> 10，左右方向键循环。"""
    if ord("1") <= key <= ord("9"):
        idx = key - ord("1")
        return idx if idx < n else selected
    if key == ord("0"):
        return 9 if n > 9 else selected
    if key in (ord("-"), ord("=")):
        return 10 if n > 10 else selected
    if key == ord("a"):
        return (selected - 1) % n
    if key == ord("d"):
        return (selected + 1) % n
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collector", default="P01", help="采集者编号，如 P01")
    ap.add_argument("--scene", default="simple", choices=["simple", "complex"], help="背景类型")
    ap.add_argument("--camera", type=int, default=CAMERA_ID)
    args = ap.parse_args()

    if len(CLASSES) > 11:
        print("提示：当前词表 %d 类，超出按键上限，请用 ←/→ 或 a/d 切换类别。" % len(CLASSES))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查设备占用与权限")

    selected = 0
    counters = {c: next_index(c, args.collector, args.scene) for c in CLASSES}
    start = dict(counters)
    print("按键：1~9 选第1~9类，0 选第10类，- 选第11类，a/d 循环切换，空格保存，q 退出")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.7)
            x1, y1 = (w - side) // 2, (h - side) // 2
            x2, y2 = x1 + side, y1 + side
            vis = frame.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cls = CLASSES[selected]
            saved = counters[cls] - start[cls]
            cv2.putText(vis, "Class %d/%d: %s | %s | saved %d | [SPACE] save [q] quit"
                        % (selected + 1, len(CLASSES), cls, args.scene, saved),
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 1, cv2.LINE_AA)
            cv2.imshow("Capture", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != 255:
                selected = select_class(key, selected, len(CLASSES))
            if key == 32:  # space
                cls = CLASSES[selected]
                idx = counters[cls]
                stem = "%s_%s_%s_%03d" % (cls, args.collector, args.scene, idx)
                img_path = RAW_DIR / cls / (stem + ".jpg")
                xml_path = ANNOT_DIR / cls / (stem + ".xml")
                img_path.parent.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(img_path), frame):
                    save_voc_xml(xml_path, stem + ".jpg", w, h, (x1, y1, x2, y2), cls)
                    counters[cls] += 1
                    print("saved:", img_path.name, time.strftime("%H:%M:%S"))
                else:
                    print("写入失败：", img_path)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        done = {c: counters[c] - start[c] for c in CLASSES if counters[c] != start[c]}
        if done:
            print("本次新增：", done)


if __name__ == "__main__":
    sys.exit(main())

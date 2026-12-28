"""摄像头采集自建静态手势样本，并同步生成 PascalVOC XML 手部框标签。

用法：
  python src/capture.py --collector P01 --scene simple
  数字键 1~6 选择类别，空格保存当前帧，q 退出。
标注提示：自动生成的 bbox 为画面中央取景框，可用 LabelImg 打开复核或修正。
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collector", default="P01", help="采集者编号，如 P01")
    ap.add_argument("--scene", default="simple", choices=["simple", "complex"], help="背景类型")
    ap.add_argument("--camera", type=int, default=CAMERA_ID)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查设备占用与权限")

    selected = 0
    counters = {c: 0 for c in CLASSES}
    print("数字键 1-%d 选类别，空格保存，q 退出" % len(CLASSES))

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
            cv2.putText(vis, "Class: %s (%s) | Saved: %d | [1-%d] choose [SPACE] save [q] quit"
                        % (CLASSES[selected], args.scene, counters[CLASSES[selected]], len(CLASSES)),
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 1, cv2.LINE_AA)
            cv2.imshow("Capture", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(CLASSES):
                    selected = idx
            if key == 32:  # space
                cls = CLASSES[selected]
                counters[cls] += 1
                stem = "%s_%s_%s_%03d" % (cls, args.collector, args.scene, counters[cls])
                img_path = RAW_DIR / cls / (stem + ".jpg")
                xml_path = ANNOT_DIR / cls / (stem + ".xml")
                img_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(img_path), frame)
                save_voc_xml(xml_path, stem + ".jpg", w, h, (x1, y1, x2, y2), cls)
                print("saved:", img_path.name, time.strftime("%H:%M:%S"))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

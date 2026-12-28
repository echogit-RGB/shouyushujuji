"""自建静态手势数据集加载与按批次划分。

目录约定：
  dataset/raw/<类别名>/<图像>.jpg
  dataset/annotations/<类别名>/<同名>.xml   (LabelImg PascalVOC，可选；存在时按 bbox 裁剪手部)
"""
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import ANNOT_DIR, CLASSES, IMG_SIZE, RAW_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def read_bbox(xml_path):
    """读取 PascalVOC XML 中的第一个目标框，返回 (xmin, ymin, xmax, ymax)。"""
    if not xml_path.exists():
        return None
    try:
        root = ET.parse(xml_path).getroot()
        obj = root.find("object")
        box = obj.find("bndbox") if obj is not None else None
        if box is None:
            return None
        return tuple(int(float(box.find(tag).text)) for tag in ("xmin", "ymin", "xmax", "ymax"))
    except (ET.ParseError, AttributeError, ValueError, TypeError):
        return None


def crop_hand(img, xml_path):
    bbox = read_bbox(xml_path)
    if bbox is None:
        return img
    x1, y1, x2, y2 = bbox
    w, h = img.size
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return img
    pad = int(0.12 * max(x2 - x1, y2 - y1))
    return img.crop((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)))


def collect_samples(raw_dir=RAW_DIR, annot_dir=ANNOT_DIR, classes=CLASSES):
    """返回 [(图像路径, 标注路径, 类别索引, 类别名, 批次前缀)]。"""
    samples = []
    for label_idx, cls in enumerate(classes):
        cls_dir = Path(raw_dir) / cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            xml_path = Path(annot_dir) / cls / (img_path.stem + ".xml")
            # 文件名格式：<类别>_<采集者>_<场景>_<序号>，取前三段作为批次分组键
            parts = img_path.stem.split("_")
            batch_key = "_".join(parts[:3]) if len(parts) >= 3 else img_path.stem
            samples.append((img_path, xml_path, label_idx, cls, batch_key))
    return samples


def split_by_batch(samples, val_ratio=0.15, test_ratio=0.15, seed=42):
    """按采集批次分组划分，防止同一批次连续帧跨集造成数据泄漏。"""
    rng = random.Random(seed)
    groups = {}
    for s in samples:
        groups.setdefault((s[3], s[4]), []).append(s)
    keys = sorted(groups.keys())
    rng.shuffle(keys)

    train, val, test = [], [], []
    for key in keys:
        items = groups[key]
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    return train, val, test


class HandGestureDataset(Dataset):
    def __init__(self, samples, train=False):
        self.samples = samples
        if train:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.RandomRotation(10),
                transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, xml_path, label_idx, _, _ = self.samples[idx]
        with Image.open(img_path) as im:
            img = crop_hand(im.convert("RGB"), xml_path)
            tensor = self.transform(img)
        return tensor, label_idx

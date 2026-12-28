"""项目统一配置：类别、路径、图像尺寸与判定阈值。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT / "dataset"
RAW_DIR = DATASET_ROOT / "raw"
ANNOT_DIR = DATASET_ROOT / "annotations"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

# 一期建议类别（与 docs/一期类别清单与采集方案.md 保持一致；最终以指导教师确认结果为准）
CLASSES = ["A", "B", "C", "D", "OK", "VICTORY"]

LABEL_CN = {
    "A": "手指字母 A",
    "B": "手指字母 B",
    "C": "手指字母 C",
    "D": "手指字母 D",
    "OK": "OK（同意 / 完成）",
    "VICTORY": "胜利（成功）",
}

# 静态手形纠错提示：对照《汉语手指字母方案》与《国家通用手语常用词表》核对后定稿
ERROR_TIPS = {
    "A": "请对照官方图示核对拇指位置、手指伸直与并拢程度、手掌朝向。",
    "B": "请对照官方图示核对四指并拢与拇指贴靠位置、掌心方向。",
    "C": "请对照官方图示核对手指弯曲弧度与开口大小。",
    "D": "请对照官方图示核对食指伸出与其余手指收拢形态。",
    "OK": "请使拇指与食指闭合呈环，其余三指自然舒展，掌心朝向摄像头。",
    "VICTORY": "请张开食指与中指，其余手指收拢，掌心朝向摄像头。",
}

IMG_SIZE = 224          # CNN 输入尺寸（正方形）
CAPTURE_SIZE = (640, 480)
CONFIDENCE_THRESHOLD = 0.65
CAMERA_ID = 0

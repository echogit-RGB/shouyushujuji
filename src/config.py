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

# 静态手形纠错提示：A/B/C/D 依据《汉语手指字母方案》（2019-11-01 实施）官方指式文字
# 官方 PDF: https://jyt.ah.gov.cn/group3/M00/05/31/wKg86mDn9U2AEtPeADyZIrejjNE372.pdf
ERROR_TIPS = {
    "A": "规范指式：右手伸拇指、指尖朝上，食中无名小指弯曲、指尖抵于掌心，手背向右。请核对拇指朝向与四指弯曲。",
    "B": "规范指式：右手拇指向掌心弯曲，食中无名小指并拢直立，掌心向前偏左。请核对四指并拢与掌心方向。",
    "C": "规范指式：右手拇指向上弯曲，食中无名小指并拢向下弯曲，指尖相对成 C 形，虎口朝内。请核对 C 形开口与虎口朝向。",
    "D": "规范指式：右手握拳，拇指搭在中指中节指上，虎口朝后上方。请核对握拳与拇指搭放位置。",
    "OK": "请使拇指与食指闭合呈环，其余三指自然舒展，掌心朝向摄像头（任务书示例手势，释义以教学口径为准）。",
    "VICTORY": "请张开食指与中指，其余手指收拢，掌心朝向摄像头（任务书示例手势，释义以教学口径为准）。",
}

IMG_SIZE = 224          # CNN 输入尺寸（正方形）
CAPTURE_SIZE = (640, 480)
CONFIDENCE_THRESHOLD = 0.65
CAMERA_ID = 0

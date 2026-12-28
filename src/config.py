"""项目统一配置：简化版词表、输出映射、路径与判定阈值。

简化版主流程：摄像头取帧 → 静态手势识别 → 稳定确认 →
TTS 朗读该手势对应的数字或词 → 界面显示标准示例图与该词意思。
学习模式、动作纠错、动态手语均不纳入本期范围。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT / "dataset"
RAW_DIR = DATASET_ROOT / "raw"
ANNOT_DIR = DATASET_ROOT / "annotations"
EXAMPLE_DIR = DATASET_ROOT / "examples"      # 标准示例图：<类别ID>.jpg / .png
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

# 一期词表（建议稿 6 类）：数字 + 常用静态词；最终以指导教师确认为准
# 数字与常用词取自《国家通用手语常用词表》常用词及课程任务书示例手势
CLASSES = ["ONE", "TWO", "THREE", "OK", "VICTORY", "STOP"]

# 类别 ↔ 中文名称
LABEL_CN = {
    "ONE": "数字 1",
    "TWO": "数字 2",
    "THREE": "数字 3",
    "OK": "好 / 同意（OK）",
    "VICTORY": "胜利",
    "STOP": "暂停",
}

# 类别 ↔ TTS 朗读文本（数字朗读中文数字，词朗读词名）
SPEAK_TEXT = {
    "ONE": "一",
    "TWO": "二",
    "THREE": "三",
    "OK": "好",
    "VICTORY": "胜利",
    "STOP": "暂停",
}

# 类别 ↔ 中文意思（界面展示，与朗读文本保持一致）
MEANING = {
    "ONE": "数字 1：表示数量一，用于计数、排序或回答数量问题。",
    "TWO": "数字 2：表示数量二，用于计数、排序或回答数量问题。",
    "THREE": "数字 3：表示数量三，用于计数、排序或回答数量问题。",
    "OK": "好 / 同意：表示认可、完成、没问题，可作肯定回应。",
    "VICTORY": "胜利 / 成功：表示赢、成功或庆祝，也常作加油示意。",
    "STOP": "暂停 / 停止：表示让当前动作或活动暂时停下。",
}

# 类别 ↔ 标准手形要点（仅用于示例图占位卡上的提示，
# 具体手形以《国家通用手语常用词表》与任务书示例图示为准，不用于纠错判定）
HAND_TIPS = {
    "ONE": "伸出食指，其余手指收拢（以官方数字手势图示为准）",
    "TWO": "伸出食指与中指，其余收拢（以官方图示为准）",
    "THREE": "伸出三指，其余收拢（以官方图示为准）",
    "OK": "拇指与食指成环，其余三指自然舒展",
    "VICTORY": "食指与中指张开成 V 形，其余手指收拢",
    "STOP": "五指并拢、掌心向前（任务书示例「暂停」手势）",
}

IMG_SIZE = 224          # CNN 输入尺寸（正方形）
CAPTURE_SIZE = (640, 480)
CONFIDENCE_THRESHOLD = 0.65
STABLE_FRAMES = 8       # 连续多少帧一致才确认结果并触发朗读
CAMERA_ID = 0

# TTS 语音播报
TTS_ENABLED = True
TTS_COOLDOWN = 3.0      # 同一类别在此秒数内不重复播报
TTS_RATE = 150          # 语速（字/分钟量级，pyttsx3 参数）
TTS_VOLUME = 0.9
TTS_EDGE_VOICE = "zh-CN-XiaoxiaoNeural"

# 中文显示字体候选（OpenCV 默认字体不支持中文）
CN_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]

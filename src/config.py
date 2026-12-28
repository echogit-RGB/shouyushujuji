"""项目统一配置：简化版词表、输出映射、路径与判定阈值。

简化版主流程：摄像头取帧 → 静态手势识别 → 稳定确认 →
TTS 朗读该手势对应的数字 → 界面显示标准示例图与该数字的意思。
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

# 一期词表（已确认 11 类）：国家通用手语数字手势 0-10
# 标准示例图取自《国家通用手语常用词表》官方数字图解，已放入 dataset/examples/ZERO~TEN.jpg
CLASSES = [
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE",
    "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
]

# 类别 ↔ 中文名称
LABEL_CN = {
    "ZERO": "数字 0",
    "ONE": "数字 1",
    "TWO": "数字 2",
    "THREE": "数字 3",
    "FOUR": "数字 4",
    "FIVE": "数字 5",
    "SIX": "数字 6",
    "SEVEN": "数字 7",
    "EIGHT": "数字 8",
    "NINE": "数字 9",
    "TEN": "数字 10",
    # 以下三类为可选扩展（不在一期默认词表内，示例图仍保留在 dataset/examples/）
    "OK": "好 / 同意（OK）",
    "VICTORY": "胜利",
    "STOP": "暂停",
}

# 类别 ↔ TTS 朗读文本（数字朗读中文数字）
SPEAK_TEXT = {
    "ZERO": "零",
    "ONE": "一",
    "TWO": "二",
    "THREE": "三",
    "FOUR": "四",
    "FIVE": "五",
    "SIX": "六",
    "SEVEN": "七",
    "EIGHT": "八",
    "NINE": "九",
    "TEN": "十",
    "OK": "好",
    "VICTORY": "胜利",
    "STOP": "暂停",
}

# 类别 ↔ 中文意思（界面展示，与朗读文本保持一致）
MEANING = {
    "ZERO": "数字 0：表示没有或起点，用于计数、编号与占位。",
    "ONE": "数字 1：表示数量一，用于计数、排序或回答数量问题。",
    "TWO": "数字 2：表示数量二，用于计数、排序或回答数量问题。",
    "THREE": "数字 3：表示数量三，用于计数、排序或回答数量问题。",
    "FOUR": "数字 4：表示数量四，用于计数、排序或回答数量问题。",
    "FIVE": "数字 5：表示数量五，用于计数、排序或回答数量问题。",
    "SIX": "数字 6：表示数量六，用于计数、排序或回答数量问题。",
    "SEVEN": "数字 7：表示数量七，用于计数、排序或回答数量问题。",
    "EIGHT": "数字 8：表示数量八，用于计数、排序或回答数量问题。",
    "NINE": "数字 9：表示数量九，用于计数、排序或回答数量问题。",
    "TEN": "数字 10：表示数量十，也可表示满分或完整。",
    "OK": "好 / 同意：表示认可、完成、没问题，可作肯定回应。",
    "VICTORY": "胜利 / 成功：表示赢、成功或庆祝，也常作加油示意。",
    "STOP": "暂停 / 停止：表示让当前动作或活动暂时停下。",
}

# 类别 ↔ 标准手形要点（照录官方数字图解说明，用于界面提示，不用于纠错判定）
HAND_TIPS = {
    "ZERO": "一手五指捏成圆形，虎口朝内。",
    "ONE": "一手食指直立，掌心向外（或向内）；也可以一手食指横伸，手背向外。",
    "TWO": "一手食、中指直立分开，掌心向外（或向内）；也可以一手食、中指横伸分开，手背向外。",
    "THREE": "一手中、无名、小指直立分开，掌心向外（或向内）；也可以一手中、无名、小指横伸分开，手背向外。",
    "FOUR": "一手食、中、无名、小指直立分开，掌心向外（或向内）；也可以一手食、中、无名、小指横伸分开，手背向外。",
    "FIVE": "一手五指直立张开，掌心向外（或向内）；也可以一手五指横伸张开，手背向外。",
    "SIX": "一手拇、小指直立，掌心向外（或向内）；也可以一手伸拇、小指，指尖朝左（或朝右），手背向外。",
    "SEVEN": "一手拇、食、中指相捏，指尖朝斜前方，虎口朝斜后方；也可以一手拇、食、中指相捏，指尖朝左（或朝右），虎口朝上。",
    "EIGHT": "一手伸拇、食指，掌心向外（或向内）；也可以一手伸拇、食指，手背向外。",
    "NINE": "一手食指弯曲，中节指背向上，虎口朝内。",
    "TEN": "一手食、中指直立相叠，掌心向外（或向内）；也可以一手拇、食指搭成「十」字形。",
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

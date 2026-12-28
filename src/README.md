# 源码运行说明（简化版：识别 → TTS 朗读 → 标准示例图 + 词义）

## 1. 环境准备

硬件已确认：i7-14650HX、16 GB RAM、RTX 4060 Laptop GPU 8 GB（Windows）。

```bash
pip install -r src/requirements.txt
```

- `pyttsx3` 调用本机离线语音引擎（Windows SAPI5），无需联网；若系统缺少中文语音包，朗读可能无声，可在「设置 → 时间和语言 → 语言」添加中文语音，或改用 `--tts edge`（需取消 `requirements.txt` 中 `edge-tts`、`pygame` 的注释并安装，使用在线中文语音）。
- 中文界面文字用 Pillow 渲染，字体优先取 `C:/Windows/Fonts/msyh.ttc`。
- 如需 CUDA 加速，请先按本机 CUDA 版本安装对应的 PyTorch（https://pytorch.org/get-started/locally/）。

## 2. 标准流程

在项目根目录 `shouyushujuji/` 下执行：

```bash
# 0) 生成标准示例图占位卡（正式交付前替换为真实标准图）
python src/make_examples.py

# 1) 采集自建样本（数字键选类别，空格保存，同时生成 PascalVOC XML；可用 LabelImg 复核）
python src/capture.py --collector P01 --scene simple
python src/capture.py --collector P01 --scene complex

# 2) 训练传统方法（HOG + LBP + SVM）
python src/train_traditional.py

# 3) 训练深度学习方法（MobileNetV3-Small 迁移学习，自动使用 CUDA）
python src/train_cnn.py --epochs 20

# 4) 简化版实时演示：识别后朗读 + 示例图 + 词义
python src/realtime.py --model cnn
python src/realtime.py --model traditional --tts off   # 静音对照
```

实时界面按键：`q` 退出、`s` 开关语音、`空格` 重播当前词条。

## 3. 输出说明

- `models/traditional.pkl`、`models/cnn_mobilenet.pth`：两类训练好的模型。
- `results/traditional_metrics.json`、`results/cnn_metrics.json`：准确率、单帧推理耗时、模型大小，用于任务书要求的两类方法对比表。
- `results/cnn_history.csv`：训练损失与验证准确率曲线数据。
- `results/recognition_log.csv`：每次稳定识别的时间、类别、朗读文本与置信度。
- `dataset/examples/<类别ID>.jpg`：该词条的标准示例图（占位卡待替换）。

## 4. 词表与输出映射

`src/config.py` 中 `CLASSES`、`LABEL_CN`、`SPEAK_TEXT`、`MEANING`、`HAND_TIPS` 五张表构成
「类别 ↔ 中文名称 ↔ 朗读文本 ↔ 词义 ↔ 标准示例图/手形要点」的数据字典。
新增或调整类别时，同时修改这五张表、补齐 `dataset/raw/<类别名>/` 样本与
`dataset/examples/<类别ID>.jpg`，然后重新训练两类模型。

## 5. 已知待办

1. 类别清单为建议稿（`docs/一期类别清单与采集方案.md`），最终以指导教师确认为准。
2. `capture.py` 生成的是中央取景框 bbox，建议用 LabelImg 复核手部框后再训练。
3. 标准示例图目前是占位卡，需替换为官方图示或按规范拍摄的标准手势照片。
4. 数据集划分采用按采集批次分组，防止同批次连续帧跨集泄漏。

# 源码运行说明（简化版：识别 → TTS 朗读 → 标准示例图 + 词义）

## 1. 环境准备

硬件已确认：i7-14650HX、16 GB RAM、RTX 4060 Laptop GPU 8 GB（Windows）。

```bash
# 方式一：已装好的 Anaconda 环境（推荐，先激活再装依赖）
conda activate <你的环境名>          # 建议 Python 3.10 / 3.11
pip install -r src/requirements.txt

# 方式二：新建一个 Anaconda 环境
conda create -n sign python=3.11 -y
conda activate sign
pip install -r src/requirements.txt
```

- 激活后先确认解释器指向该环境：`python -c "import sys; print(sys.executable)"`，应显示 `...\anaconda3\envs\<环境名>\python.exe`；在 VSCode/PyCharm 中也要把解释器切到这个环境。
- 用 Anaconda 时优先 `pip install` 装本项目的包（OpenCV、PyTorch、Flask 等），不要用 `conda install` 混装，避免与 `numpy`/`pyttsx3` 版本冲突；若 `pip` 报 SSL 或超时，可使用国内镜像：`pip install -r src/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`。

- `pyttsx3` 调用本机离线语音引擎（Windows SAPI5），无需联网；若系统缺少中文语音包，朗读可能无声，可在「设置 → 时间和语言 → 语言」添加中文语音，或改用 `--tts edge`（需取消 `requirements.txt` 中 `edge-tts`、`pygame` 的注释并安装，使用在线中文语音）或前端的「浏览器语音」。
- 中文界面文字用 Pillow 渲染，字体优先取 `C:/Windows/Fonts/msyh.ttc`。
- 如需 CUDA 加速，请先按本机 CUDA 版本安装对应的 PyTorch（https://pytorch.org/get-started/locally/）。
- 可选 YOLO 路线：取消 `ultralytics` 注释并安装（AGPL-3.0）。

## 2. 标准流程（课程评分主线）

在项目根目录 `shouyushujuji/` 下执行：

```bash
# 0) 仅对缺失类别补生成示例图占位卡（已就位的官方数字图解 ZERO~TEN.jpg 会自动保留）
python src/make_examples.py

# 1) 采集自建样本（1~9、0、- 选 11 类，a/d 循环切换，空格保存，同时生成 PascalVOC XML；可用 LabelImg 复核）
python src/capture.py --collector P01 --scene simple
python src/capture.py --collector P01 --scene complex
python src/capture.py --collector P02 --scene simple   # 协助者出镜，满足「≥2 位采集者」

# 1.5) 采集进度与质量自检（刷新 dataset/采集进度表.md 与 results/dataset_progress.csv）
python src/check_dataset.py
python src/check_dataset.py --strict                   # 未达每类 150 张时返回非 0

# 2) 传统方法（任务书两类方法之一）：HOG + LBP + SVM
python src/train_traditional.py

# 3) 深度学习方法（任务书核心）：CNN / 迁移学习
python src/train_cnn.py --arch mobilenet --epochs 30    # 迁移学习（默认）
python src/train_cnn.py --arch simple_cnn --epochs 30   # 自设计 CNN（结构对照）
python src/train_cnn.py --arch resnet18 --epochs 30     # ResNet-18 迁移学习

# 4) 汇总两类方法对比实验（准确率 / 速度 / 模型大小）
python src/evaluate_compare.py

# 5) 桌面版实时演示：识别后朗读 + 示例图 + 词义
python src/realtime.py --model cnn
python src/realtime.py --model traditional --tts off
```

实时界面按键：`q` 退出、`s` 开关语音、`空格` 重播当前词条。

## 3. Web 前端交互页面

```bash
python src/server.py            # 打开 http://127.0.0.1:5000
python src/server.py --model traditional
```

页面支持：MJPEG 实时画面、识别结果/置信度/标准示例图/词义同屏展示、词表预览、模型与 CNN 架构热切换、后端/浏览器 TTS 与静音、识别记录。详见 `docs/前端交互页面说明.md`。

## 4. 可选 YOLO 增强路线

```bash
python src/voc_to_yolo.py                          # PascalVOC → YOLO 格式 + data.yaml
python src/train_yolo.py --mode detect --epochs 50
python src/realtime.py --model yolo                 # 或前端切换「YOLO」
```

YOLO 同样是 CNN 系深度学习，可作第三种实现或手部定位前端，但**不替代**任务书要求的两类方法对比；许可 AGPL-3.0。完整利弊见 `docs/YOLO 方案评估.md`。

## 5. 输出说明

- `models/traditional.pkl`、`models/cnn_<arch>.pth`、`models/yolo_gesture.pt`：训练好的权重（大文件默认不入库）。
- `results/traditional_metrics.json`、`results/cnn_metrics.json`、`results/yolo_metrics.json`：准确率（或 mAP）、单帧推理耗时、模型大小、参数量。
- `results/cnn_history.csv` / `cnn_history.png`：训练损失与验证准确率曲线；`results/confusion_matrix.csv`：测试集混淆矩阵。
- `results/method_comparison.csv`、`docs/两类方法对比实验报告.md`：由 `evaluate_compare.py` 生成的两类方法对比表与实验报告主体。
- `results/recognition_log.csv`：每次稳定识别的时间、类别、朗读文本与置信度。
- `dataset/采集进度表.md`、`results/dataset_progress.csv`：各类已采数量、距 150 张差额、simple/complex 分布、采集者数与 XML 校验结果（由 `check_dataset.py` 生成）。
- `dataset/examples/<类别ID>.jpg`：该词条的标准示例图（数字 0-10 为官方数字图解，统一 600×840）。

## 6. 词表与输出映射

`src/config.py` 中 `CLASSES`、`LABEL_CN`、`SPEAK_TEXT`、`MEANING`、`HAND_TIPS` 五张表构成
「类别 ↔ 中文名称 ↔ 朗读文本 ↔ 词义 ↔ 标准示例图/手形要点」的数据字典。
新增或调整类别时，同时修改这五张表、补齐 `dataset/raw/<类别名>/` 样本与
`dataset/examples/<类别ID>.jpg`，然后重新训练两类模型。

## 7. 已知待办

1. 一期词表已确认为数字 0-10 共 11 类（`docs/一期类别清单与采集方案.md`），`OK`/`VICTORY`/`STOP` 作为可选扩展保留。
2. `capture.py` 生成的是中央取景框 bbox，建议用 LabelImg 复核手部框后再训练；使用 YOLO 检测路线时框质量直接影响效果。
3. 标准示例图（数字 0-10）已替换为官方数字图解；如扩展新类别，需补对应示例图。
4. 数据集划分采用按采集批次分组，防止同批次连续帧跨集泄漏。

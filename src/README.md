# 源码运行说明（一期静态手势）

## 1. 环境准备

硬件已确认：i7-14650HX、16 GB RAM、RTX 4060 Laptop GPU 8 GB。

```bash
pip install -r src/requirements.txt
```

如需 CUDA 加速，请先按本机 CUDA 版本安装对应的 PyTorch（https://pytorch.org/get-started/locally/）。

## 2. 标准流程

在项目根目录 `shouyushujuji/` 下执行：

```bash
# 1) 采集自建样本（数字键选类别，空格保存，同时生成 PascalVOC XML；可用 LabelImg 复核）
python src/capture.py --collector P01 --scene simple
python src/capture.py --collector P01 --scene complex

# 2) 训练传统方法（HOG + LBP + SVM）
python src/train_traditional.py

# 3) 训练深度学习方法（MobileNetV3-Small 迁移学习，自动使用 CUDA）
python src/train_cnn.py --epochs 20

# 4) 实时翻译模式
python src/realtime.py --model cnn

# 5) 学习/纠错模式（指定目标手势）
python src/realtime.py --model cnn --target A
```

## 3. 输出说明

- `models/traditional.pkl`、`models/cnn_mobilenet.pth`：两类训练好的模型。
- `results/traditional_metrics.json`、`results/cnn_metrics.json`：准确率、单帧推理耗时、模型大小，用于任务书要求的两类方法对比表。
- `results/cnn_history.csv`：训练损失与验证准确率曲线数据。
- `results/practice_log.csv`：学习模式的逐次练习记录。

## 4. 已知待办

1. 类别清单为建议稿（`docs/一期类别清单与采集方案.md`），最终以指导教师确认为准；改动类别后同步修改 `src/config.py`。
2. `capture.py` 生成的是中央取景框 bbox，建议用 LabelImg 复核手部框后再训练。
3. 数据集划分采用按采集批次分组，防止同批次连续帧跨集泄漏。

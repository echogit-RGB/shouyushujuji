# shouyushujuji — 手语手势数据集与项目仓库

本项目面向计算机视觉课程项目「基于摄像头实时识别的手语翻译平台（简化版）」，用于存放自建静态手势数据集、标注文件、标准示例图、训练与演示代码及实验材料。

## 1. 简化版目标（本轮范围变更）

**主流程：摄像头识别手势 → TTS 朗读该手势对应的数字或词 → 界面显示标准示例图及该词意思。**

- 语义规范：《国家通用手语常用词表》（2018 年 7 月 1 日实施，收录 5668 个常用词）。
- 一期识别词表（已确认 11 类）：国家通用手语数字手势 **0-10**（`ZERO`～`TEN`），标准示例图采用官方数字图解；`OK`、`VICTORY`、`STOP` 作为可选扩展保留在配置中。
- 《汉语手指字母方案》（2019 年修订版，32 个指式 = 30 个基本指式 + ê、ü 2 个带动作加符指式）作为拼音指式的规范参考，**不再作为一期识别类别**。
- 每个类别须同时维护「朗读文本 / 标准示例图 / 中文意思」，见 `src/config.py` 与 `docs/一期类别清单与采集方案.md`。
- 不做：手语学习模式、动作纠错、连续/动态手语、交互指令映射；仅覆盖静态手势。
- 课程硬基线不变：自建数据集（≥3 类、每类 ≥150 张、LabelImg 标注）、传统方法与 CNN 两类模型对比实验、实时演示程序、实验报告与答辩材料。

## 2. 目录结构

- `dataset/raw/<类别名>/`：原始静态手势图像，尺寸一致，建议 640×480 或以上。
- `dataset/annotations/`：LabelImg 生成的 PascalVOC XML 类别标签文件（与原始图像一一对应）。
- `dataset/examples/<类别ID>.jpg`：该词条的标准示例图（数字 0-10 已使用官方数字图解，统一 600×840）。
- `src/`：两类方法训练与对比、TTS 播报、桌面实时演示、Web 服务端、示例图生成、YOLO 可选路线。
- `web/`：前端交互页面（`index.html` / `style.css` / `app.js`）。
- `docs/`：类别清单与采集方案、简化版功能规格、两类方法对比实验报告、YOLO 方案评估、前端页面说明、公开数据集调研。
- `models/`、`results/`：模型权重与实验结果（大文件默认不入库）。

## 3. 快速开始

```bash
conda activate <你的环境>              # 已装好的 Anaconda 环境
pip install -r src/requirements.txt
python src/make_examples.py          # 仅为缺失类别补占位卡（官方数字图解会保留）
python src/capture.py --collector P01 --scene simple    # 采集，1~9/0/- 选 11 类，a/d 切换
python src/check_dataset.py          # 刷新 dataset/采集进度表.md（每类 ≥150 张自检）
python src/train_traditional.py      # 传统方法：HOG+LBP+SVM
python src/train_cnn.py --arch mobilenet --epochs 30   # 深度学习：CNN/迁移学习
python src/evaluate_compare.py       # 两类方法对比表与实验报告
python src/realtime.py --model cnn   # 桌面版：识别 → 朗读 → 示例图 + 词义
python src/server.py                 # Web 版：http://127.0.0.1:5000
```

详见 `src/README.md` 与 `docs/前端交互页面说明.md`。

## 3.1 深度学习方法与可选 YOLO（对应任务书 40 分项）

1. `src/models.py` 提供 3 种 CNN 实现：自设计 `SimpleCNN`、`MobileNetV3-Small` 迁移学习（默认）、`ResNet-18` 迁移学习，用 `--arch` 切换；训练脚本输出训练曲线、混淆矩阵、准确率/单帧耗时/模型大小/参数量，`src/evaluate_compare.py` 汇总「传统方法 vs CNN」对比表与实验报告。
2. YOLO **可以用**：`src/voc_to_yolo.py` 把 LabelImg 标注转为 YOLO 格式，`src/train_yolo.py` 训练 `yolo11n.pt`/`yolo26n.pt` 检测器，一次推理输出手部框 + 手势类别 + 置信度，复杂背景更鲁棒、与标注体系天然对齐、预训练收敛快。它属于 CNN 系深度学习，可作第三种实现或加分增强，**不替代**任务书的两类方法对比；许可 AGPL-3.0。利弊与落地顺序见 `docs/YOLO 方案评估.md`。

## 4. 采集规范（对齐课程任务书）

1. 不少于 3 类静态手势；每类总样本数不低于 150 张。
2. 不同光照、简单背景与复杂背景下采集，保证多样性。
3. 图像尺寸一致，建议 640×480 或以上。
4. 使用 LabelImg 为每张图像生成对应类别标签文件。
5. 在自建数据集上划分训练集 / 验证集 / 测试集，并防数据泄漏。

## 5. 单人完成的说明与待确认项

本项目由 1 人独立完成开发。任务书「每类手势需由至少 2 位不同组员在不同光照、简单背景/复杂背景下采集」与单人完成情况存在冲突，建议邀请同学协助出镜采集（协助者不计入项目成员）或请指导教师确认评分口径，并在数据集说明文档中如实记录采集者与分工。

## 6. 许可证

- 代码（`src/`、`web/`、文档）：采用仓库根目录 `LICENSE` 中的 **MIT License**，可自由使用、修改与再分发，仅需保留版权声明。
- `dataset/examples/` 的标准示例图：取自《国家通用手语常用词表》相关公开图解，仅用于课程教学与学习对照，**不随 MIT 许可再分发**，详见 `dataset/README.md`。
- `dataset/raw/` 自建采集图像：仅用于本课程项目，如需对外发布须取得出镜者同意，并遵守学校与课程要求。

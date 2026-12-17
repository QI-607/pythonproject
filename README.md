# Project 4 · 多模态图文检索：OpenCLIP 双塔的 NumPy 实现

深圳大学《Python 程序设计》Project 4 个人作业仓库。全部模型代码只用 **NumPy + Python 标准库 + Pillow** 写成，不依赖 PyTorch 等深度学习框架。

- 实验报告：[`report/main.pdf`](report/main.pdf)（LaTeX 源码：[`report/main.tex`](report/main.tex)，基于 SZU 实验报告模板）
- 学生代码包：[`project4-multimodal-student/`](project4-multimodal-student/)

## 我完成的实现

在课程给出的学生版骨架上，我补全了 9 组、共 45 处标记为 `TODO` 的关键步骤：

| 练习 | 文件 / 方法 | 内容 |
| --- | --- | --- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 图像切块与轴顺序：`[B,3,224,224]` → `[B,49,3072]` |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 多头拆分：`D → H × 64` |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | QKV 投影、缩放点积、softmax 与拼接输出 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 前置 LayerNorm、MLP 与两次残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | patch 投影、[CLS] 拼接与位置编码 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 12 层编码、取 [CLS]、投影与 L2 归一化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 因果文本编码、取首个 EOT 池化 |
| TODO-08 | `clip.py` / `CLIP.similarity` | 归一化向量的相似度矩阵 `images @ texts.T` |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 对称 InfoNCE 损失 |

实现中我遵循的几条关键约定（也是调试时最容易出错的地方）：

- OpenCLIP 线性层权重是 `[out,in]`，所以 `in_proj_weight`、`out_proj`、`mlp.c_fc`、`mlp.c_proj` 都要右乘转置；`visual.proj` 与 `text_projection` 是 `[in,out]`，不能转置。
- 图像塔 `causal=False`（patch 之间双向注意），文本塔 `causal=True`（位置 i 只看 0..i，尾部 PAD 不影响 EOT）。
- 文本池化取每个样本**第一个** `EOT=49407`，而不是最后一个。
- 所有向量在两塔出口做 L2 归一化，单位向量的内积即余弦相似度。

## 环境与复现

需要 Python 3.9+、`numpy>=1.24`、`Pillow>=10`，纯 CPU 离线运行，无需 GPU。

```bash
cd project4-multimodal-student
python -m pip install -r requirements.txt

# 教师参考数值 + 10 个案例检查
python -B test.py --check

# 单条查询
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 交互模式；加 --output 可把结果图片、图注和 results.json 导出到指定目录
python -B test.py --interactive
python -B test.py --text "a basketball player" --output results
```

演示数据 `demo_data/` 随仓库提供，保留原目录结构即可。模型权重见下面单独说明。

### 关于模型权重 `openclip.npz`

`project4-multimodal-student/openclip.npz` 是课程发放的 OpenCLIP ViT-B/32 微调权重，约 **613 MB**，超过 GitHub 单文件 100 MB 的限制，因此没有放进本仓库。复现前请把课程发给你的 `openclip.npz` 复制到 `project4-multimodal-student/` 下（与 `clip.py` 同级），然后执行上面的命令即可；`CLIP.__init__` 会按脚本所在目录自动定位该文件。

## 本机检查结果

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

说明：10 个案例是课程提供的精选样例，10/10 只用于验证实现的数值正确性，不代表在完整数据集上的准确率。

## 关键维度变化

| 阶段 | 图像塔 | 文本塔 |
| --- | --- | --- |
| 输入 | `[B,3,224,224]` | `[B,77]` int64 token |
| 分块 / 嵌入 | `[B,49,3072]` → `[B,49,768]` | `[B,77,512]` |
| 拼接 [CLS] / 位置编码 | `[B,50,768]` | `[B,77,512]` |
| 每层注意力（换轴后） | `[B,12,50,64]` | `[B,8,77,64]` |
| Transformer ×12 输出 | `[B,50,768]` | `[B,77,512]` |
| 池化 | 取 [CLS]：`[B,768]` | 取首个 EOT：`[B,512]` |
| 投影 / L2 归一化 | `[B,512]`，范数 1 | `[B,512]`，范数 1 |

## 目录结构

```text
.
├── README.md                        本文件
├── .gitignore
├── report/
│   ├── main.tex                     实验报告 LaTeX 源码（SZU 报告模板改写）
│   └── main.pdf                     实验报告 PDF（封面 + 4 页正文 + 批阅页）
└── project4-multimodal-student/     学生代码包
    ├── image_encoder.py             图像塔（TODO-01 ~ 06）
    ├── text_encoder.py              文本塔（TODO-07）
    ├── clip.py                      相似度、损失与检索（TODO-08 ~ 09）
    ├── preprocess_image.py / preprocess_text.py / helpers.py / test.py
    ├── requirements.txt
    └── demo_data/                   10 条演示图片、案例与教师参考特征
```

实验报告模板来自 <https://github.com/ChaoFan996/Experiment-Report-Template-SZU>（SZU Experiment Report Template）。

## GitHub 仓库上传说明

本仓库地址：<https://github.com/QI-607/pythonproject>

本目录是可直接推送的仓库根目录：

```bash
git init
git add .
git commit -m "P4: OpenCLIP dual-tower implementation and experiment report"
git branch -M main
git remote add origin https://github.com/QI-607/pythonproject.git
git push -u origin main
```

`.gitignore` 已排除本地工作区、缓存、LaTeX 编译辅助文件，以及因体积限制无法上传的 `openclip.npz`。

# deep-learning

深度学习入门学习与实践项目，包含从零理解机器学习/深度学习区别的最小示例，以及调用预训练模型的中文情感分析应用。

## 目录结构

```
.
├── 01_intro/                 # 入门对比示例
│   ├── ml_xor.py             # 机器学习：逻辑回归解决 XOR（需人工特征）
│   └── dl_xor.py             # 深度学习：两层神经网络解决 XOR（自动学特征）
├── 02_sentiment/             # 预训练模型应用
│   └── sentiment_demo.py     # 中文评论情感分析（正面/负面）
├── agent.md                  # 学习规则说明
└── README.md
```

## 环境要求

- Python 3.10+
- 操作系统：Linux（CPU 即可运行）

## 依赖

| 依赖 | 版本 | 用途 |
|---|---|---|
| numpy | 1.26.4 | 数值计算（XOR 示例） |
| torch | 2.x（CPU 版即可） | 神经网络（XOR 示例） |
| transformers | 5.x（已验证 5.20.2） | 加载预训练情感分析模型 |
| pillow | 12.x | transformers 图片处理依赖 |
| brotli | 1.2.1 | 模型下载解码（配合 httpx2） |

> 说明：本项目的第三方依赖安装在项目内的 `.deps/` 目录（已在 `.gitignore` 中忽略），没有改动系统 Python 环境。运行带 `PYTHONPATH=.deps` 即可加载这些依赖。

## 安装依赖

如果系统缺少 `python3-venv`（ensurepip 不可用），可以用 `--target` 方式把依赖装到项目目录内：

```bash
# 在项目根目录执行
python3 -m pip install --target .deps "numpy==1.26.4" transformers pillow brotli

# 若系统还没有 torch，再执行：
python3 -m pip install --target .deps torch
```

如果你的环境支持虚拟环境，也可以自行创建 venv 后安装同样的包。

## 使用方法

### 1. 机器学习 vs 深度学习：XOR 对比

```bash
PYTHONPATH=.deps python3 01_intro/ml_xor.py
PYTHONPATH=.deps python3 01_intro/dl_xor.py
```

预期结果：

- `ml_xor.py`：原始特征准确率 0.5；人工加入 `x1*x2` 特征后准确率达到 1.0。
- `dl_xor.py`：两层神经网络（2 → 8 → 1）无需人工特征即可达到准确率 1.0。

### 2. 中文情感分析

```bash
PYTHONPATH=.deps python3 02_sentiment/sentiment_demo.py
```

说明：

- 使用预训练模型 `uer/roberta-base-finetuned-jd-binary-chinese`（中文电商评论二分类，`0=负面`、`1=正面`）。
- 首次运行会从 `https://hf-mirror.com` 下载约 400MB 模型，模型缓存保存在项目内的 `.cache/huggingface`。
- 修改 `sentiment_demo.py` 中的 `texts` 列表即可测试自己的句子。

## 注意事项

- `.deps/`、`.cache/`、`.vscode/`、`__pycache__/` 均已加入 `.gitignore`，不会被提交到 Git。
- 如果 HuggingFace 直连不可用，脚本已默认使用 `HF_ENDPOINT=https://hf-mirror.com`。
- 依赖中固定 `numpy==1.26.4`，是为了兼容系统自带的旧版 scipy，避免 `np.Inf` 等接口在 numpy 2.x 中被移除导致报错。

import os

# 把模型缓存限制在项目目录内，并使用国内镜像
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache", "huggingface"))

from transformers import pipeline  # noqa: E402

MODEL = "uer/roberta-base-finetuned-jd-binary-chinese"

print("正在加载模型（首次运行会下载约 400MB，请稍候）...")
clf = pipeline("text-classification", model=MODEL)

texts = [
    "这个商品质量很好，物流也很快",
    "质量太差了，客服也不理人",
    "还行吧，和描述差不多",
    "刚买回来就坏了，再也不买这家了",
]

for text in texts:
    result = clf(text)[0]
    is_positive = "positive" in result["label"].lower() or result["label"] == "1"
    label = "正面" if is_positive else "负面"
    print(f"{label}  置信度={result['score']:.4f}  | {text}")

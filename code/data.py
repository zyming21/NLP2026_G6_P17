from datasets import load_dataset

ds = load_dataset(
    "openai/gsm8k", "main",
    revision="740312add88f781978c0658806c59bc2815b9866"
)

# 先保存原始行号，方便逐题追溯
test = ds["test"]
test = test.add_column("sample_id", list(range(len(test))))

# 固定种子，打乱后取200题，再分成四份
selected = test.shuffle(seed=42).select(range(200))

for i, member in enumerate("ABCD"):
    selected.select(range(i * 50, (i + 1) * 50)).to_json(
        f"{member}_test_50.jsonl"
    )

# 从训练集固定取20题，仅用于检查流程
ds["train"].select(range(20)).to_json("pilot_train_20.jsonl")
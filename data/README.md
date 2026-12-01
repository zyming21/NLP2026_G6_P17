# 数据来源与固定分片

本包使用 Cobbe 等人的 GSM8K 英文小学数学应用题，配置 `main`。来源为 [OpenAI GSM8K 固定数据修订](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)，完整版本 `740312add88f781978c0658806c59bc2815b9866`。原始项目 [OpenAI grade-school-math](https://github.com/openai/grade-school-math) 以 MIT 许可发布。本包包含固定小分片及训练试跑小样本，随附 [原始许可](LICENSE-GSM8K.txt)。

## 划分与样本 ID

向原始 `test`（1,319 行）添加从 0 开始的 `sample_id`，调用 `shuffle(seed=42)`，取前 200 行，按顺序每 50 行分为 A/B/C/D。数值参考答案为 `answer` 中最后一个 `####` 后的字符串。训练集最前 20 行用于试跑，单独保存。

| 文件 | 样本范围 | 正式实验的 ID 证据 |
|---|---|---|
| [A_test_50.jsonl](A_test_50.jsonl) | 打乱后第 1–50 行 | [A 清单](../results/main/A/A_simple_ids.txt) |
| [B_test_50.jsonl](B_test_50.jsonl) | 第 51–100 行 | [B 清单](../results/main/B/样本ID清单.csv) |
| [C_test_50.jsonl](C_test_50.jsonl) | 第 101–150 行 | [C 清单](../results/main/C/C_sample_ids.csv) |
| [D_test_50.jsonl](D_test_50.jsonl) | 第 151–200 行 | [D 清单](../results/main/D/04_sample_ids_50.csv) |
| [pilot_train_20.jsonl](pilot_train_20.jsonl) | 训练集第 1–20 行 | 试跑，不计入 200 题 |

数字 ID 以 `sample_id` 为准。部分交接稿沿用 `GSM8K-T795`、`GSM8K-B1145` 等展示编号，可在合并 JSONL 中按展示编号或原始整数匹配。四片的固定题集和 200 个唯一 ID 会由复算代码校验。

## 取得及校验

本包五份题单的字节级校验见 [SHA256SUMS.txt](SHA256SUMS.txt)。A/B/D 的脚本目录保留了各自运行所用的副本，以支持原有入口。

可在提交包根目录借助 Python 与 `datasets` 从固定版本重新获取。建议写入独立目录，再比较记录与 ID。不同库版本序列化出来的字节可能有差异。

```powershell
python -m pip install datasets
New-Item -ItemType Directory -Force .\data_rebuild | Out-Null
Push-Location .\data_rebuild
python ..\code\data.py
Pop-Location
Get-FileHash .\data\*.jsonl -Algorithm SHA256
```

# NLP2026 G6 · P17｜两阶段 Zero-shot-CoT 的数学推理验证

本组在固定的 GSM8K 测试集 200 题上，对比直接回答、两阶段 CoT 和单阶段 CoT。四个分片各 50 题，各自按实际部署、提示及评分规则运行。两种 CoT 条件在每题共享同一段第一阶段输出。此提交为方法迁移验证。

## 用原始记录复算（约 1 秒，汇报演示入口）

在解压后的提交包根目录打开 PowerShell。需要 Python 3.10 或更新版本，复算使用标准库。

```powershell
python -X utf8 code/C/final_merge_200.py --submission-root . --output-dir results/recheck
```

应输出直接回答 `44/200 (22.0%)`、两阶段 `185/200 (92.5%)`、单阶段 `175/200 (87.5%)`，以及两组配对变化 `143/2`、`10/0`（转对/转错）。预期新目录包含逐题 JSONL、逐题 CSV、汇总 JSON、准确率与成本表。若要重绘准确率图，安装 Matplotlib 后加 `--plot`。5 分钟主讲及 1 分钟实机演示步骤见 [演示说明](results/汇报与证据演示.md)。

- 逐题查证从 [200 题 JSONL](results/cases/原始逐题记录_200.jsonl) 开始，按整数 `sample_id` 或 `item_id` 搜索。每行有参考答案 `gold`、三条件 `conds`、输出 `output`、共享推理 `stage1`、判分与提取标记，以及 `config_ref` 和原记录中的配置指纹 `config_id`。配置说明按 `shard` 查看对应小节。
- [准确率表](results/cases/200题三组结果汇总.csv)、[配对统计](results/cases/汇总_200.json)、[逐片成本](results/cases/四片生成成本.csv)、[本次复算日志](results/recompute.log)、[19 个完整案例](results/cases/附录A_案例完整列表.md)、[补充实验 B](results/main/B/补充实验/说明.md)、[补充实验 D](results/main/D/补充实验/说明.md)。
- 原始记录与调用证据见 [A](results/main/A/formal)、[B](results/main/B/original_handoff)、[C](results/main/C/C_results_50.jsonl)、[D](results/main/D/补充实验/原始记录)。A 有服务日志与独立调用日志，B/C/D 的逐题记录保存调用、结束原因和用量等实际可得字段。随机种子及环境见 [实验配置](configs/实验配置.md)。
- `results/main/` 按 A/B/C/D 归档，B、D 各有 `补充实验/`，C 的个人案例放在 `C/案例/`。`results/cases/` 存放全组 200 题汇总及合并案例。
- 固定题单已经随包提供。重新生成和校验步骤见 [数据说明](data/README.md)。权重、运行时下载和校验见 [实验配置的权重与运行时部分](configs/实验配置.md#权重与运行时)。代码来源见 [实现说明](code/SOURCES.md)。

## 从模型重跑（按分片）

以下命令均从提交包根目录运行。原始证据位于 `results/`，重跑日志默认写入各自的代码目录或指定的新目录。表中的耗时为历史记录或估算，包含生成阶段时另行注明。

| 片 | 运行环境 | 50 题参考耗时 | 输出入口 |
|---|---|---|---|
| A | Windows x64、NVIDIA CUDA、llama.cpp b12242、Python 3.10+（标准库） | 原记录约 4 分钟，不含下载与加载 | `code/A/runs/submit_A/` 的 `records.jsonl`、`calls.jsonl`、`summary.json` |
| B | Windows x64、Python 3.12.6、torch 2.6.0+cu124、transformers 4.57.3、bitsandbytes 0.49.2、accelerate；原运行 RTX 4060 Laptop 8 GB | 修正版实测 46 分 9 秒 | `code/B/results/B_rerun_v2.jsonl` 与汇总文件 |
| C | Python 3.10+（标准库）、SiliconFlow API、调用者自己的 `SILICONFLOW_API_KEY` | 直接与两阶段累加约 8 分钟，阶段一只算一次 | `code/C/C_rerun_v3.jsonl` 与同前缀汇总 |
| D | Windows x64、NVIDIA CUDA、llama.cpp b12242、Python 3.10+（标准库） | 历史调用记录合计约 4 分钟，另计模型加载及文件写入 | `code/D/outputs/formal/adapted_s512a32/records.jsonl`，每题三条条件记录 |

### A · llama.cpp 本地运行

下载命令会显示进度、支持续传和 SHA-256 校验。事先下载的文件可按 [实验配置的权重与运行时部分](configs/实验配置.md#权重与运行时) 的名称放入对应目录。

```powershell
Push-Location code/A
powershell -NoProfile -ExecutionPolicy Bypass -File .\download_models.ps1 -ModelSource Official
Expand-Archive -Path .\downloads\llama-b12242-bin-win-cuda-13.5-x64.zip -DestinationPath .\llama -Force
Expand-Archive -Path .\downloads\cudart-llama-bin-win-cuda-13.5-x64.zip -DestinationPath .\llama -Force
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_experiment.ps1 -Mode check
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_experiment.ps1 -Mode formal -Member A -Output .\runs\submit_A
Pop-Location
```

检查入口 `-Mode check` 检查本地运行时和模型。只验证计划时可加 `-Plan`。已存在的正式输出目录请换一个新目录。

### B · Transformers 本地 NF4

在自己的 Python 环境中安装依赖。首次下载约 5.55 GB，下载器需要网络。

```powershell
Push-Location code/B
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.57.3 bitsandbytes==0.49.2 accelerate requests matplotlib scipy
python b_selftest.py
python b_download.py
python b_run.py --split test --conditions direct,two_stage_A,single_stage_A --out results/B_rerun_v2.jsonl --resume
python b_verify.py --in results/B_rerun_v2.jsonl
python b_analyze.py --in results/B_rerun_v2.jsonl --tag B_rerun_v2
Pop-Location
```

### C · SiliconFlow API

在终端会话中设置自己的 `SILICONFLOW_API_KEY` 后执行。正式原记录使用 `Qwen/Qwen2.5-7B-Instruct`，两条件答案阶段生成上限为 128 / 64，第一阶段 512。接口用量及耗时受当时服务状态影响。

```powershell
python -X utf8 code/C/run_c_experiment_v3.py --input data/C_test_50.jsonl --output code/C/C_rerun_v3.jsonl --provider siliconflow --shard C
```

### D · llama.cpp 本地运行及补充实验

在 `code/D/models/` 下放置 GGUF，在 `code/D/models/llama/` 下放置与 A 相同、解压齐全的运行时。可复用 A 下载的文件。退出 A 的本地服务器后，在第一个终端启动 D 服务，第二个终端运行实验与分析。

```powershell
# 终端 1（提交包根目录）
powershell -NoProfile -ExecutionPolicy Bypass -File .\code\D\tools\serve.ps1

# 终端 2（提交包根目录）
python -X utf8 code/D/src/runner.py --split formal --variant adapted
python -X utf8 code/D/src/analyze.py --split formal --run adapted_s512a32
```

D 分片的 `--stage1-max 128` 重跑预算对照，`--variant literal` 重跑提示对照，运行名按配置分目录。B/D 的补充实验题目、参数、原始记录列于各自的补充材料。

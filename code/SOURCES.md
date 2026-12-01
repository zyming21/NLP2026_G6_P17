# 代码来源、版本与改动

项目方法出自 Kojima 等，NeurIPS 2022，*Large Language Models are Zero-Shot Reasoners* §3.1、Figure 2，GSM8K 对照见 Table 1。论文附录 A.1 指向 [作者仓库 zero_shot_cot](https://github.com/kojima-takeshi188/zero_shot_cot)，论文未钉住 commit 或 release。复现入口使用本包冻结的成员实现；对照范围为作者的两阶段调用、`Q:/A:` 提示、GSM8K 的 `####` 取值和数值抽取口径。B 参考过作者实现并做了本地接口适配，原仓库的参考副本及历史脚本由其公开地址获取。

| 实现 | 保留及主要改动 | 运行或评分入口 |
|---|---|---|
| A | 两次调用与固定推理触发句；改用 llama.cpp 聊天接口，数值约束放入系统消息，按 `declared-bare-last-v1` 提取和容差判分 | [运行](A/run_experiment.py)、[评分](A/experiment_scoring.py) |
| B | 论文 `Q:/A:` 字面模板及数字触发句；Completion API 改为本地 Transformers/chat 前缀续写、NF4 与贪心，评分改为显式声明优先、末尾兜底、Decimal 精确比较 | [运行](B/b_run.py)、[设置](B/b_config.py)、[评分](B/b_common.py) |
| C | SiliconFlow OpenAI 兼容接口，三条件共用第一阶段，直接 128、提取 64，规则 `explicit-then-conclusion-line-then-last-number-v2` | [运行与评分](C/run_c_experiment_v3.py)、[全组复算](C/final_merge_200.py) |
| D | 本地 llama.cpp，adapted/literal 两种提示变体，数字提取 v1.1 支持分数，保留阶段标记、分条件长度与续跑记录 | [运行](D/src/runner.py)、[评分](D/src/answer_extract.py)、[核验](D/src/analyze.py) |

合稿的全组复算脚本以各片原始判分为输入，检查分片、参考答案与第一阶段复用，逐条补齐配置入口，计算 Wilson 区间和双侧精确 McNemar 检验。各片实际配置、模型版本及运行时校验信息见 [全组实验配置](../configs/实验配置.md)。

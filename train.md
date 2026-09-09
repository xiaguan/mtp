# 训练 MTP draft 模型：流程与 infra

这份手记讲我们怎么把一个 DFlash 风格的 MTP draft 模型训出来，重点在 infra：数据从哪来、一个 training step 里发生了什么、多卡怎么切、断了怎么续、最后怎么验收并交给 serving。调参细节不在这里。

## 0. 总览

```mermaid
flowchart LR
    A[源 prompt 集] -->|target 自己 regenerate| B[regen parquet 数据集]
    B -->|validate| C[校验通过 + 尾部 holdout shard]
    C -->|torchrun train_distributed| D[run 目录: checkpoint + train.jsonl]
    D -->|holdout teacher-forced| E[训练口径指标]
    D -->|decode tau on GSM8K| F[serving 口径 tau]
    F -->|导出 state dict + kern_export| G[serving 权重]
```

| 阶段 | 入口 | 产物 |
|---|---|---|
| 数据生成 | `regenerate_qwen3_4b.py` | `train-*.parquet`，带 `output_token_ids` |
| 数据校验 | `validate_regenerated_dataset.py` | 一行 JSON 统计，出错即抛 |
| 训练 | `train_distributed.py` | `run.json`、`train.jsonl`、`checkpoint-step-*.pt`、`completed.json` |
| 训练口径评估 | `evaluate_experiment.py` | holdout 上的 CE / acceptance |
| serving 口径评估 | bench 目录里的 `decode_tau.py` | free / walk tau + 真值门 |
| 导出 | 手工 | `model.safetensors` + `kern_export.json` |

核心结论先说：

- **数据由 target 自己生成，并把采样出来的 token id 原样存下来。** draft 要拟合的是 target 的 decode 分布。
- **训练指标和 serving 指标是两个口径**，前者稳定高估。对外引用接受长度一律用 decode tau。
- **checkpoint 完整可续**：模型、优化器、每个 rank 的数据游标和随机数状态都在里面，恢复后数据顺序不变。

## 1. 生成数据集

### 为什么要 regenerate

draft 的任务是猜 target 接下来会 decode 出什么。拿现成 SFT 数据里的人写答案训，学到的是"人会怎么说"，和 target 的 token 分布有偏差。所以我们只从源数据集借 prompt，回复全部由 target（Qwen3-4B，关闭 thinking）重新采样。

生成的量级如下（prompt 已套 chat template，输出上限 512）。换 target 或换上限，输出侧会变，prompt 侧基本不变：

| | 总量 | 每行均值 |
|---|---:|---:|
| prefill（prompt token） | 137M | 116 |
| decode（输出 token） | 414M | 350 |

prompt 短、输出长，所以生成成本几乎全在 decode 侧。

同样重要的是**存 token id 而不只存文本**。文本再 tokenize 一遍不保证得到同样的 id 序列，而 draft 的监督信号正是这个精确序列。训练时 prompt 走 chat template 重新 tokenize，answer 直接用存下来的 id。

### 生成与校验

生成端是一个 vLLM server，客户端顺序扫源 parquet，按 shard 攒 prompt 并发请求，要求返回 `token_ids`。每个 shard 先写临时文件再 rename，目录里任何一个正式 shard 都是完整的；`--resume` 数已有行数从源流里跳过即可。生成参数写进 parquet 的 schema metadata，采样 seed 是 `base + row id`，重跑同一行得到同一份回复。

校验脚本做一次流式全量扫描：shard 连续、metadata 一致、输出行与源 prompt 一一对应、token id 在词表内、`success` 行以 EOS 结尾、抽样行把 id decode 回来与文本逐字比对。任何一条不满足直接抛错。

### 数据集长什么样

| 指标 | 值 |
|---|---:|
| 行数 | 1.18M |
| shard 数 | 294 |
| 以 EOS 结束的比例 | 68% |
| 撞到 512 token 上限的比例 | 32% |
| 平均回复长度 | 350 token |

撞上限的行**也训**，target 在这些位置的 decode 行为同样真实。

数据集做过 benchmark 去污染：GSM8K test、MATH-500、HumanEval、MT-Bench 的命中行已删掉，MMLU / MATH 全集等仍有残留。**这决定了 serving 验收用 GSM8K**，别拿 MMLU 或 MATH 家族来评。holdout 就是数据目录的最后两个 shard，训练不读，评估只读。

## 2. 一条训练样本长什么样

`tokenize_last_answer` 把一行变成训练输入：前面的回合套 chat template tokenize 成 prompt，答案直接用 `output_token_ids`，拼接后截断到 `max_length`，再算出合法 anchor 集合（answer 区间内且能放下一整个 block 的位置）。没有合法 anchor 的行会被跳过，换 block size 时这个损耗要心里有数：

| block size | 数据保留比例 |
|---|---:|
| 16 | 接近全部 |
| 32 | 84.8% |

draft 的预测单位是一个 block：给定 anchor 位置的真实 token，一次并行猜出后面 block_size − 1 个。每行随机抽固定个数的 anchor，不够的有放回补齐，batch 张量形状固定。

`build_dflash_batch` 把 context 和所有 block 的 query 拼成一条长序列：

```
 kv 轴:  [ context 0 .. L-1 | block_0 (B 个) | block_1 (B 个) | ... ]
 query:                       ^ 每个 block 的 B 个位置是 query
```

block 内第 0 个位置是 anchor 的真实 token，其余填 mask token。每个 query 只能看到**context 中严格早于自己 anchor 的位置**和**自己 block 内部**。position id 用绝对位置。

这个 mask 顺带解决了 right-pad：padding 只在 context 尾部，而 anchor 必然在合法区间内，pad 位置永远不会被任何 query 看到。所以多行 batch 直接 right-pad，不需要额外的 padding mask。

## 3. 一个 training step 在做什么

```mermaid
flowchart TB
    R[RankRowStream 取 rows_per_step 行] --> T[tokenize + 抽 anchor, right-pad]
    T --> TF["target forward (no_grad)<br/>取若干中间层 hidden + 末层 hidden"]
    TF --> DF["draft forward (DDP)<br/>context 特征 + mask token embedding"]
    DF --> LM["target lm_head (冻结, 共享)"]
    LM --> L[loss + metrics]
    L --> B[backward + clip]
    B --> O["Muon (矩阵) + AdamW (其余)"]
```

### target 侧

target 全程冻结，每步一次完整 forward，拿两样东西：按 draft 配置的 `target_layer_ids` 取若干**中间层 hidden** 拼接成 context 特征；**末层 hidden** 直接过 `lm_head` 得到 target 自己的 logits，只用来算"target 对这个 token 有多确定"和"draft 是否命中 target 的 top-1"，不参与梯度。

末层 hidden 是否已经 norm 过这件事我们踩过坑：旧仓库多做了一次 RMSNorm 再取 argmax 当 label，约 17% 的 label 错了，训练指标一路涨而真实 decode 变差。由此定下规矩：**新的 label 或指标函数上线前，必须和真实 decode 轨迹对一次 argmax 一致率。**

### draft 侧

draft 是几层 Qwen3 结构的 decoder，输入是 `fc` 投影后的 target 特征加 block 位置的 mask token embedding，输出 hidden 过 target 的 `lm_head`，自己不带输出层。

默认实验（`two_tap_markov`）在纯 DFlash 之上加了 block 内两点动态 mixer 和一个低秩 Markov head，初始化保证初始 logits 与不加时完全一致。infra 上只需要记住：**这些额外权重存在 checkpoint 里，serving 端必须实现对应 forward**（第 6 节有数据）。

### loss 与指标

token 级 CE 是基础目标，另有几个变体由 `--loss-objective` 选择，这里不展开。指标里几个要认得的：

| 指标 | 含义 |
|---|---|
| `greedy_acceptance_length` | teacher-forced 下 greedy 前缀命中长度 + 1 |
| `full_block_rate` | 整个 block 全对的比例，看 block size 是否成了天花板 |
| `acceptance_vs_target_top1` | 和 target 自己的 argmax 比，剔除采样噪声 |
| `target_confidence_mean` | target 对记录 token 的平均概率 |

数据是 target **采样**出来的，实测 target 对自己采出的 token 平均概率约 0.93，剩下约 7% 是采样噪声，draft 无论怎么学都猜不中。看 draft 的真实能力，`acceptance_vs_target_top1` 比对记录 token 的版本更准。

### 优化器

二维矩阵走 Muon，其余走 AdamW。Markov head 和 selector 的 codebook 虽是二维，但它是按 token 查表的 embedding，Muon 会把 batch 里没出现过的十几万行也推动，所以单独划给 AdamW。

模型权重是 bf16，优化器 step 的是一份 fp32 master copy，step 完写回。训练后期每步的相对更新量已经小于 bf16 的尾数间隔，直接在 bf16 上 step 会把大部分更新舍掉（第一代正式 run 后期每步只有约 17% 的元素真的变了）。

## 4. 多卡、checkpoint 与恢复

### 数据切分

`RankRowStream` 把训练 shard 的总行数按 rank 均分成**连续不相交**的区间，每个 rank 一次加载一个 parquet slice，读到末尾回头并把 cycle 加一。**没有 shuffle**，换来的是游标可以用三个整数（cycle、slice、row）精确描述。总步数由行数、epoch、world size 和 rows-per-step 算出来。

### 同步点与 checkpoint

DDP 只包 draft。每步 backward 前先 all-reduce 一次"objective 是否有限"，任何 rank 出现 NaN 整个作业立即退出。

rank 0 负责写 checkpoint，其他 rank 通过 gather 交上自己的运行时状态：

| 内容 | 说明 |
|---|---|
| 模型 state dict | bf16，含 mixer、Markov head 等全部额外权重 |
| fp32 master weights + 两个优化器状态 | |
| 每个 rank 的数据游标与 RNG 状态 | anchor 抽样、torch、CUDA |
| 架构描述、loss 目标、world size、总步数 | 恢复时逐项比对 |

先写临时文件再 rename，目录里不会出现半个 checkpoint。写完统计 storage root 总占用，超限就删掉刚写的并让作业失败，避免写满共享盘。

### 恢复

`--resume` 时逐项校验：架构、总步数必须一致；loss 目标和 world size 不一致默认拒绝，显式加 flag 才放行。通过后恢复模型、master、优化器和每个 rank 的游标与 RNG，数据顺序和 anchor 抽样与不中断时完全一致。`--reset-optimizer-state` 只加载权重、重建优化器状态，用于加载旧 checkpoint 或有意换优化器状态续训，配套 `--resume-rewarmup-steps` 把学习率再线性拉一遍。`--stop-step` 可以把长 run 拆段跑。

### 已知的坑

- **两个 DDP 训练不能共卡**，会在 NCCL 上互相饿死。评估类作业可以 `srun --overlap` 挤进训练的 allocation，训练不行。
- 单行 step 是 launch-bound 的，多行 right-pad 才能把 GPU 吃满，再往上词表大小的 logits 会先撞显存带宽。

| 配置 | 吞吐 |
|---|---:|
| 1 行 / step | ~14k labels/s |
| 16 行 / step | ~180k labels/s |

## 5. 可观测性

run 目录里：`run.json` 记全部配置、参数量、数据行数和 git revision；`train.jsonl` 每隔若干步一行 JSON，指标是所有 rank 的平均；`completed.json` 跑完写；`stderr.log` 是 torchrun 的标准错误。

两类观测按更低频率采：**梯度范数按参数家族拆分**（fc、conv、markov、selector、逐层），看新加的组件有没有在学；**参数更新采样**在 step 前后各做一次快照，算每个家族的相对更新量、有效步长、梯度与更新的余弦、被改动的元素比例。后者是判断某个模块"有没有动"最直接的证据，测吞吐时关掉。

仓库里的单卡 `train_probe*` 脚本是观测实验而非训练入口：一张卡上放 target 和 draft，一条样本一条样本地跑。想看某个改动前几百步的行为，用它比 torchrun 快得多。

## 6. 评估的两个口径

也许你会问，训练日志里的 acceptance 已经很好看了，为什么还要另外评。因为它和 serving 里的接受长度不是一个东西。

**训练口径**（`evaluate_experiment.py`）在 holdout shard 上按训练方式构造 block，统计 CE 和 acceptance。它有两个系统性偏差：position-uniform（每个 anchor 等权，而真实 decode 是 renewal walk，长接受的位置更容易被跳过）和 teacher-forced（context 是记录 token，而 serving 里是 target 自己的轨迹）。

**serving 口径**（`decode_tau.py`）在 GSM8K test 上给两个读数：**free** 是完整的 spec decode 循环，tau = 生成 token 数 / 轮数，这就是 serving；**walk** 先生成 greedy 参考轨迹，再在固定轨迹上模拟 renewal walk，顺便给出训练口径的 uniform 均值，三个数放一起看偏差。另有一道**真值门**：target argmax 与参考轨迹的一致率低于 0.99，说明 label 或 forward 有问题，数字不可信。

| checkpoint | free tau | walk tau | uniform（训练口径） |
|---|---:|---:|---:|
| b32-deep8, step 25200 | 8.97 | 8.89 | 13.09 |
| 632M b16, final | 8.08 | 8.09 | 10.11 |

训练口径高估约 1.5 倍，free 与 walk 吻合。

## 7. 交付给 serving

导出很朴素：从 checkpoint 取出 `model` state dict 存成 safetensors，旁边放 `kern_export.json` 记 block size、target layer ids、experiment 名、mask token id 和 step。

要紧的是 serving 端必须完整实现训练架构。同一个 checkpoint，不同加载方式：

| 加载方式 | free tau |
|---|---:|
| 完整（mixer + Markov head） | 8.97 |
| 忽略 Markov head | 4.19 |
| 当普通 DFlash 加载（额外权重被静默丢弃） | 1.20 |

"另一台机器上接受率只有 0.xx"就是最后一行：不认识额外权重的集成用 `strict=False` 加载，什么都不报错。所以导出保留训练时的原名，让不匹配在加载时直接暴露。

另外 draft 只在 chat 模板格式的输入上有效，裸散文 prompt 在 HF 和 kern 里都只有约 1.7 的 tau，问题出在训练数据分布，与集成无关。

## 8. 小结

用 target 自己生成并存下 token id 的数据，在冻结 target 的中间层特征上训一个并行猜 block 的 draft，checkpoint 携带全部可续状态，最终以 serving 口径的 decode tau 验收。最容易出事的三处：label 与真实 decode 不一致（真值门）、训练口径被当 serving 数字引用（两套口径分开报）、serving 端静默丢权重（原名导出，strict 加载）。

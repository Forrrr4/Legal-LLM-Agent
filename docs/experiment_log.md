# 训练实验记录

> 每次训练(本地验证 or 云端正式训练)的超参和结果记录在下面的表格里,
> 云端训练执行前的检查清单见文末"云端训练检查清单"一节。

## 训练记录表

| 日期 | 配置文件 | 模型 | 硬件 | steps | 有效 batch | lr | 峰值显存 | 用时 | train_loss | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-08-13 | configs/local_sft.yaml | Qwen2.5-0.5B-Instruct | RTX 3060 6GB (本地) | 120 | 8 (1×8 累积) | 2e-4 | 2.04GB | ~8.4min | 前5步均值1.49 / 后5步均值1.58(噪声大,趋势不明显) | 第一次跑通,120 步噪声太大看不出趋势,改成 300 步重跑,见下一行 |
| 2026-08-13 | configs/local_sft.yaml | Qwen2.5-0.5B-Instruct | RTX 3060 6GB (本地) | 300 | 8 (1×8 累积) | 2e-4 | 2.04GB | ~21min | 前1/3均值1.541→中1/3均值1.447→后1/3均值1.354(单调下降);token 准确率 0.776→0.803 | 300 步趋势明显好于 120 步,验收通过。LoRA 权重与 CSV 见 outputs/local_sft_qwen0.5b/ |
| 2026-08-14 | configs/cloud_sft.yaml | Qwen2.5-7B-Instruct(QLoRA 4bit NF4,r=32/alpha=64) | 3x RTX 4090 24GB(云端,DeepSpeed ZeRO-2) | 936(3 epoch,15000 样本,有效batch=48) | 48(4×3卡×4累积) | 2e-4(cosine,warmup=28) | 11-13GB/卡(24GB 卡有余量) | ~88min(01:39-03:07) | step10 loss=1.43→step930 loss=0.83,单调下降;token 准确率 0.706→0.806;grad_norm 全程 0.24~0.58,无爆炸/NaN | **本项目第一次确认云端 7B QLoRA 训练完整跑通 3 epoch。** 过程中修复第 4 个真实 bug(ninja 不在 PATH,详见 agent_progress_log.md)。LoRA 权重(161MB adapter_model.safetensors)与训练日志已同步回本地 outputs/cloud_sft_qwen7b/(逐 checkpoint 600/800/936 步的完整 optimizer state 只留在云主机上,已判断没有额外保留价值未同步);尚未合并量化/未做 7B 规模评估 |
| 2026-08-14 | configs/local_dpo.yaml | Qwen2.5-0.5B-Instruct(SFT LoRA 基础上继续训练,DPO r=8/alpha=16,beta=0.1) | RTX 3060 6GB(本地) | 60(5 epoch,47 条偏好对,有效batch=4) | 4(1×4累积) | 5e-5(cosine,warmup=10%) | 3.24GB | ~13.5min | loss 0.693(ln2,理论初始值)→0.011;rewards/accuracies 0.5~0.75→1.0;rewards/margins 0.03→~5,收敛干净 | Phase 3 验收标准要求的"本地小模型跑通完整 DPO 循环"。偏好对数据由 build_dpo_dataset.py 从本地 SFT 模型采样生成,规则打分(RuleBasedScorer)选 chosen/rejected,60 条采样里 47 条通过打分差距阈值 |

## 评估结果对比(本地 0.5B vs 云端 7B AWQ 量化)

2026-08-14,在同一份 25 条占位测试集(`src/evaluation/testset/legal_qa_testset.json`)
上,分别用本地 SFT 小模型和云端训练+合并+AWQ 量化后的 7B 模型跑了一遍
`eval_metrics.py` + `eval_llm_judge.py --mock`(mock 分数是规则伪造的,不代表真实
质量,但同一套规则下的横向对比有参考意义):

| 模型 | rouge-1 | rouge-2 | rouge-l | judge-correctness(mock) | judge-professionalism(mock) | judge-completeness(mock) |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct + local SFT LoRA(本地) | 0.4981 | 0.3587 | 0.4536 | 2.20 | 4.48 | 3.72 |
| Qwen2.5-7B-Instruct + cloud SFT LoRA,合并+AWQ 4bit 量化(云端生成回答,本地评分) | 0.6660 | 0.5508 | 0.6127 | 3.12 | 4.52 | 4.16 |

7B 全面优于 0.5B,符合预期。量化模型(5.2GB)已同步到本地
`outputs/cloud_sft_qwen7b_awq/`,评估报告/预测结果在
`outputs/eval/cloud_sft_qwen7b_awq/`。局限性同 Phase 4:测试集和训练集有重叠、
mock 分数非真实 LLM 判断,详见 `src/evaluation/testset/README.md`。

## 云端训练检查清单

> 在人工于云主机上真正执行 `deepspeed --num_gpus=3 src/training/train_sft.py
> --config configs/cloud_sft.yaml` 之前,请过一遍下面这份清单。
> 这是"准备工作",不代表已经触发真实云端训练/计费。

### 1. 模型规模与硬件

| 项目 | 取值 |
|---|---|
| 基座模型 | `Qwen/Qwen2.5-7B-Instruct`(约 7B 参数) |
| 训练方式 | QLoRA:4bit NF4 量化基座 + LoRA(r=32, alpha=64,覆盖 7 个线性层) |
| 卡数 | 3x RTX 3090(单卡 24GB,共 72GB) |
| 分布式方案 | DeepSpeed ZeRO Stage 2(`configs/deepspeed_zero2.json`),数据并行,
  optimizer state/gradient 分片,不做 CPU offload(显存宽裕,offload 会拖慢速度) |
| 有效 batch size | per_device=4 × 3 卡 × 梯度累积 4 = **48** |
| 训练数据规模 | 计划从 DISC-Law-SFT + CAIL2018-Small 采样 **1万~2万条**(不用全量) |
| 训练轮数 | 3 epoch |
| 上下文长度 | 2048 tokens |

### 2. 预估训练时长(粗估,供参考,不是精确 benchmark)

- 参考本地 Qwen2.5-0.5B(约 5 亿参数)在 RTX 3060 上单卡 batch=1、累积=8 时约
  4.1~4.3 秒/optimizer-step。
- 云端 Qwen2.5-7B 参数量约为本地验证模型的 14 倍,但硬件从 1 张 3060 换成 3 张
  3090(单卡算力更强 + 3 卡并行),且用了 4bit 量化降低访存压力,预计单
  optimizer-step 耗时数量级与本地验证接近或略高(**保守估计 5~15 秒/step**,
  实际以云主机跑起来的真实数字为准,不作为最终依据)。
- 按 1.5 万条训练数据、有效 batch=48、3 epoch 估算:
  `1.5万 / 48 × 3 ≈ 940` 个 optimizer step。
  按保守 10 秒/step 估算,**预计训练主循环耗时 ~2.6 小时**(不含环境搭建、
  数据准备、模型下载、保存 checkpoint 的时间,实际会更长)。

### 3. 预估费用(需要你根据实际云厂商报价自行核算,这里只给出估算方法)

```
预估费用 ≈ (预估训练时长 + 环境准备/模型下载缓冲时间) × 3卡 RTX 3090 云主机的每小时单价
```

建议按训练主循环预估时长(~2.6 小时)再加 1~1.5 小时缓冲(环境搭建、
模型/数据下载、debug 时间)来估算总时长,再乘以实际选定云厂商的 3x RTX 3090
实例每小时单价,作为本次训练的费用估算。**这一步需要你手动确认云厂商报价后
再决定是否执行,本项目不会自动调用任何云厂商计费接口。**

### 4. 执行前确认事项

- [x] `data/processed/sft_train.jsonl` 已按规划生成(2026-08-13:DISC-Law-SFT
      全量文件流式下载前 12000 条 + CAIL2018 `data_valid.json` 流式读取前 12000 条,
      分别跑 `clean.py` 后剩 11683 / 11912 条,合并池 23595 条,
      `build_sft_dataset.py --sample-size 15000` 随机采样得到最终 15000 条,
      CAIL2018 7536 条 + DISC-Law-SFT 7464 条,基本均衡。原 Phase 0 的
      500 条 `_sample.jsonl` 保留未删,新增 `_full.jsonl` 作为扩容后的原始数据)
- [ ] `configs/cloud_sft.yaml` 里的模型规模、卡数等参数未被误改(这类修改属于
      CLAUDE.md 红线第 3 条,需要人工确认)
- [ ] 云主机上 `pip install -r requirements.txt` 装好了 `deepspeed`、`bitsandbytes`
      (本地开发环境不强制要求装这两个,详见 README)
- [x] 已经跑过 `python src/training/train_sft.py --config configs/cloud_sft.yaml
      --dry-run --allow-cloud-config`,配置结构校验通过(2026-08-13,针对上面
      新生成的 15000 条真实数据重新跑过一次,数据格式校验同样通过)
- [x] 已经和云厂商确认好实例报价:3x RTX 4090 24GB 实例(型号与检查清单第 1 节
      原先写的 3x RTX 3090 不同,详见下方"硬件变更"说明),2026-08-13 21:29:46
      开始运行
- [x] 训练开始后有人盯着,能及时发现 OOM / loss 异常等情况并手动中断,
      避免无人值守导致不必要的计费(2026-08-14 起,由 Claude 直接 SSH 连接云主机
      定期查看进程/GPU/日志状态,用户全程在场确认)

**硬件变更说明**:实际用于本次云端训练的实例是 **3x RTX 4090(24GB/卡)**,
而不是本节第 1 小节原先规划的 3x RTX 3090。卡数(3)和单卡显存(24GB)不变,
`configs/cloud_sft.yaml` 里的 batch size / DeepSpeed 配置不需要因此调整,
不涉及 CLAUDE.md 红线第 3 条(模型规模、卡数)。4090 算力/带宽通常优于 3090,
预计实际训练时长会短于本节第 2 小节按 3090 估算的 ~2.6 小时(粗估 4090 上
主循环可能在 45 分钟~2 小时区间,以云主机上实测 s/step 为准)。

### 5. 2026-08-14:实例恢复后重新执行训练(第 4 个真实 bug + 首次确认端到端跑通)

上次会话在训练"已重新拉起但未确认端到端跑通"时暂停(用户中途下线)。本次用户恢复了
云主机,明确同意 Claude 直接 SSH 连接执行后续操作(不再是"Claude 写命令、用户在自己
终端跑"的模式;这次会话里 SSH 出站没有被 Claude Code 工具层拦截,和上一次会话的情况
不同,具体原因不明,可能是分类器的会话级判断)。

**实例状态排查结果:**
- `/data`(k8s PVC 持久卷)完整保留:已下载的 `Qwen2.5-7B-Instruct` 权重完整
  (4 个 safetensors 分片,总计约 15GB)、`/data/miniconda` 里的 `torch` conda 环境
  完整保留(torch 2.10.0+cu128、transformers 5.15.0、peft 0.20.0、trl 1.10.0、
  deepspeed 0.19.5、bitsandbytes 0.50.0 全部已装好,无需重装)。
- `/root`(容器根盘)重启后被清空:上次 `git clone` 的代码、`scp` 上传的训练数据、
  上次训练的 nohup 日志全部丢失,需要重新传。这印证了上次会话记录里"root 盘重启会丢、
  `/data` 会保留"的猜测,这次是在"实例释放后恢复"的场景下被验证的。
- 本次把代码+训练数据重新打包上传到了 **`/data/legal-llm-agent`**(而不是 `/root`
  下面),这样下次如果实例又被恢复,代码和数据也不会再丢。

**第 4 个真实 bug(前 3 个——`--local_rank` 参数、`cloud_config` 校验分支、
`warmup_steps=0`——这次都没有复现,说明上次的修复是有效的):**
DeepSpeed 的 `FusedAdam` 优化器需要用 `ninja` JIT 编译一个 CUDA 算子,第一次启动训练时
在优化器初始化阶段崩溃,报错 `Unable to JIT load the fused_adam op due to ninja not
being installed`。排查发现 `ninja` 其实已经通过 pip 装在 `torch` conda 环境里
(`/data/miniconda/envs/torch/bin/ninja` 文件存在),但启动训练时用的是直接调用
`/data/miniconda/envs/torch/bin/deepspeed` 全路径可执行文件,没有真正 `conda activate`,
导致 `PATH` 里不包含这个 conda 环境的 `bin` 目录,DeepSpeed 内部按 `PATH` 查找 `ninja`
可执行文件时找不到。改成 `source /data/miniconda/etc/profile.d/conda.sh && conda
activate torch` 再启动后,`PATH` 正确包含了 ninja 所在目录,问题解决。

**首次确认端到端跑通:** 训练重新拉起后,模型加载(4bit NF4 量化)、tokenizer 加载、
15000 条数据的 tokenize/构建 label/丢弃全 mask 样本预处理、DeepSpeed ZeRO-2 引擎初始化
(含 FusedAdam JIT 编译)全部顺利通过,进入真正的训练循环。第 10 步(`logging_steps=10`)
CSV 日志:`loss=1.43, grad_norm=0.399, learning_rate=6.91e-05, mean_token_accuracy=0.706`,
数值健康,无 NaN/爆炸。三张 GPU 利用率 90-100%,显存各约 11-13GB(24GB 卡还有余量)。
实测速度约 5.6~6 秒/step,总 936 step,预计训练主循环耗时约 87~93 分钟,与检查清单里
"4090 上 45 分钟~2 小时"的预估区间吻合。训练进程用
`source conda.sh && conda activate torch && setsid nohup deepspeed ... &` 方式启动,
脱离 SSH 会话生命周期,即使连接断开(这台主机连接不稳定,已出现过几次超时)训练也不会被杀。

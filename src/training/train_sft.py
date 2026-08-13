"""LoRA / QLoRA 监督微调(SFT)训练入口。

同一份脚本通过切换 `--config` 即可在本地(小模型、单卡、6GB 显存)和云端
(Qwen2.5-7B、多卡、DeepSpeed ZeRO-2)之间切换,不为云端单独写一份脚本
(见 CLAUDE.md 第六节 Phase 2 要求)。

用法:
    # 本地小模型验证(默认路径,允许直接触发)
    python src/training/train_sft.py --config configs/local_sft.yaml

    # 只做一次 forward+backward,检查显存是否会 OOM,不做真正训练/不保存权重
    python src/training/train_sft.py --config configs/local_sft.yaml --dry-run

    # 云端配置:标记为 cloud_config: true 的配置,本地默认不允许直接触发完整训练;
    # 仅允许配合 --dry-run + --allow-cloud-config 做代码路径校验(不代表真实云端资源占用)。
    # 真正的云端执行必须由人工在云主机上手动运行本命令。
    python src/training/train_sft.py --config configs/cloud_sft.yaml --dry-run --allow-cloud-config

数据格式:训练文件是 build_sft_dataset.py 产出的 jsonl,每行
    {"instruction": str, "input": str, "output": str, "meta": {...}}
本脚本内部转换成 trl SFTTrainer 的 prompt/completion 格式,并通过
`completion_only_loss=True` 保证只在 assistant 回复部分计算 loss。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

# 允许本文件既能 `python src/training/train_sft.py ...` 直接当脚本跑(DeepSpeed
# 多卡启动器就是这样调用的),也能 `python -m src.training.train_sft` 当模块跑;
# 直接脚本执行时 sys.path[0] 只有 src/training/,没有项目根目录,下面的包内导入
# 会报 ModuleNotFoundError,所以这里手动把项目根目录加进 sys.path。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.common import (
    CsvSwanlabCallback,
    build_lora_config,
    build_quantization_config,
    estimate_total_steps,
    load_config,
    load_jsonl as load_sft_jsonl,
    maybe_init_swanlab,
    print_gpu_memory,
)

logger = logging.getLogger("train_sft")


def build_prompt_completion_dataset(records: list[dict], tokenizer) -> Dataset:
    """把 instruction/input/output 转成 trl 的 prompt/completion 格式。

    prompt 用 tokenizer 的 chat template 渲染(含 assistant 生成起始符),
    completion 后面手动拼上 eos_token,让模型学会在回答结束时停止生成。
    """
    prompts, completions = [], []
    for r in records:
        instruction = r["instruction"].strip()
        extra_input = (r.get("input") or "").strip()
        user_content = instruction if not extra_input else f"{instruction}\n{extra_input}"
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        completion = r["output"].strip() + tokenizer.eos_token
        prompts.append(prompt)
        completions.append(completion)
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def run_dry_run(model, tokenizer, dataset: Dataset, cfg: dict) -> None:
    """只取一个 batch 做 forward+backward,检查显存是否会 OOM,不更新参数、不保存权重。"""
    print_gpu_memory("dry-run 加载模型后、forward 前")

    batch_size = cfg["training"]["per_device_train_batch_size"]
    max_len = cfg["data"]["max_seq_length"]
    n = min(batch_size, len(dataset))
    examples = dataset.select(range(n))

    input_ids_list, labels_list = [], []
    for ex in examples:
        prompt_ids = tokenizer(ex["prompt"], add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(ex["completion"], add_special_tokens=False)["input_ids"]
        ids = (prompt_ids + completion_ids)[:max_len]
        labels = ([-100] * len(prompt_ids) + completion_ids)[:max_len]
        input_ids_list.append(ids)
        labels_list.append(labels)

    max_batch_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id
    input_ids = torch.full((n, max_batch_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((n, max_batch_len), dtype=torch.long)
    labels = torch.full((n, max_batch_len), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(zip(input_ids_list, labels_list)):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention_mask[i, : len(ids)] = 1
        labels[i, : len(labs)] = torch.tensor(labs)

    device = next(model.parameters()).device
    input_ids, attention_mask, labels = (
        input_ids.to(device),
        attention_mask.to(device),
        labels.to(device),
    )

    model.train()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    logger.info("dry-run forward 完成,batch_size=%d, seq_len=%d, loss=%.4f", n, max_batch_len, loss.item())
    loss.backward()
    logger.info("dry-run backward 完成,未发生 OOM")
    print_gpu_memory("dry-run 结束后(本次运行峰值显存)")
    model.zero_grad(set_to_none=True)


def validate_cloud_config_paths(cfg: dict) -> None:
    """cloud_config 的『代码路径校验』:不下载/加载 Qwen2.5-7B 真实权重,
    只校验云端配置本身的结构和本脚本里云端特有的代码分支。

    真正会跑满 6GB 显存、走 tokenizer/模型加载/forward+backward 的那部分代码路径,
    已经在本地小模型 `--dry-run`(见 run_dry_run)里用同一份代码验证过了;
    这里额外校验的是云端独有的三块:LoRA rank 更大的配置、4bit 量化配置构造、
    DeepSpeed ZeRO-2 json 的结构,以及(如果已经存在的话)最终训练数据的格式。
    """
    logger.info("cloud_config 校验模式:不下载/加载 7B 权重,仅校验配置结构与云端特有代码路径")

    lora_config = build_lora_config(cfg["lora"])
    logger.info(
        "LoRA 配置构造成功: r=%d alpha=%d target_modules=%s",
        lora_config.r,
        lora_config.lora_alpha,
        lora_config.target_modules,
    )

    quant_cfg = build_quantization_config(cfg["quantization"])
    logger.info("量化配置构造成功(仅构造,未实际加载权重): %s", quant_cfg)

    ds_path_str = cfg.get("deepspeed_config")
    if not ds_path_str:
        raise SystemExit("cloud_config 未设置 deepspeed_config 路径")
    ds_path = Path(ds_path_str)
    if not ds_path.exists():
        raise SystemExit(f"deepspeed_config 文件不存在: {ds_path}")
    with open(ds_path, encoding="utf-8") as f:
        ds_cfg = json.load(f)
    stage = ds_cfg.get("zero_optimization", {}).get("stage")
    if stage != 2:
        raise SystemExit(f"期望 DeepSpeed ZeRO stage=2,实际读到 {stage!r}")
    logger.info("DeepSpeed 配置文件校验通过: %s (ZeRO stage=%s)", ds_path, stage)

    data_path = Path(cfg["data"]["train_path"])
    if not data_path.exists():
        logger.warning(
            "云端训练数据 %s 尚不存在(Phase 2 阶段只做配置准备,正式数据在真正云端训练前"
            "另行按 data/data_card.md 的规划扩大采样生成),跳过数据格式校验",
            data_path,
        )
    else:
        records = load_sft_jsonl(data_path)
        sample = records[:50]
        bad = [r for r in sample if not r.get("instruction", "").strip() or not r.get("output", "").strip()]
        if bad:
            raise SystemExit(f"云端训练数据格式校验失败:抽查前 {len(sample)} 条中有 {len(bad)} 条缺少 instruction/output")
        logger.info("云端训练数据格式校验通过(抽查前 %d 条): %s", len(sample), data_path)

    logger.info(
        "cloud_config 代码路径校验全部通过。注意:未下载/加载 Qwen2.5-7B 真实权重,"
        "不代表真实云端资源占用;tokenizer/模型加载/forward+backward 的代码路径"
        "已经通过本地小模型 --dry-run 验证一致(同一份 train_sft.py)。"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA/QLoRA SFT 训练入口(本地/云端共用)")
    parser.add_argument("--config", type=Path, required=True, help="训练配置 yaml 路径")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做一次 forward+backward 做显存/正确性预检查,不做完整训练、不保存权重",
    )
    parser.add_argument(
        "--allow-cloud-config",
        action="store_true",
        help="显式确认要在本地环境处理一个 cloud_config: true 的配置"
        "(仅用于本地 --dry-run 代码路径校验,不代表真实云端资源占用)",
    )
    parser.add_argument(
        "--execute-cloud-training",
        action="store_true",
        help="在云主机上真正执行 cloud_config: true 的完整训练(会下载/加载真实权重、"
        "占用显存、产生云端计费)。必须显式加上这个参数,--allow-cloud-config 只用于"
        "本地代码路径校验,不会触发真正训练。",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help=argparse.SUPPRESS,  # DeepSpeed 多卡启动器会自动注入这个参数,脚本本身不直接使用
        # (分布式初始化读取的是 LOCAL_RANK 环境变量,由 HF Trainer/DeepSpeed 内部处理),
        # 这里只是为了不让 argparse 因为收到未声明的参数而报错退出。
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)

    if cfg.get("cloud_config"):
        if args.execute_cloud_training:
            # 显式确认要真正执行:跳过下面的校验分支,继续往下走真实的
            # tokenizer/模型加载/训练流程(和本地 config 完全同一份代码路径)。
            logger.warning(
                "已加 --execute-cloud-training:即将真正加载 Qwen2.5-7B 权重并开始训练,"
                "会占用显存、产生云端计费。"
            )
        elif not args.allow_cloud_config:
            raise SystemExit(
                "该配置标记为 cloud_config: true(用于云端 7B 训练),默认命令不允许直接触发。\n"
                "如果只是想做本地代码路径校验,请显式加上 --allow-cloud-config(并配合 --dry-run)。\n"
                "如果是在云主机上要真正执行训练,请显式加上 --execute-cloud-training。"
            )
        elif not args.dry_run:
            raise SystemExit(
                "红线:--allow-cloud-config 只用于本地代码路径校验,必须配合 --dry-run。\n"
                "如果是在云主机上要真正执行训练,请显式加上 --execute-cloud-training"
                "(而不是 --allow-cloud-config)。"
            )

    if cfg.get("cloud_config") and not args.execute_cloud_training:
        # cloud_config 走轻量级的"配置结构+代码路径"校验,不下载/加载 7B 真实权重
        # (见 validate_cloud_config_paths 的说明),校验完直接返回,不继续往下走
        # tokenizer/模型加载的真实流程。
        validate_cloud_config_paths(cfg)
        return

    set_seed(cfg["training"].get("seed", 42))

    logger.info("加载 tokenizer: %s", cfg["model"]["name_or_path"])
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name_or_path"], trust_remote_code=cfg["model"].get("trust_remote_code", False)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = build_quantization_config(cfg["quantization"])
    dtype = getattr(torch, cfg["model"].get("torch_dtype", "bfloat16"))

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": cfg["model"].get("trust_remote_code", False),
        "dtype": dtype,
    }
    if quant_cfg is not None:
        model_kwargs["quantization_config"] = quant_cfg
    # DeepSpeed 场景由 DeepSpeed 自己管理设备放置,不能再手动指定 device_map
    if torch.cuda.is_available() and not cfg.get("deepspeed_config"):
        model_kwargs["device_map"] = {"": 0}

    logger.info("加载模型: %s (dtype=%s, 4bit=%s)", cfg["model"]["name_or_path"], dtype, quant_cfg is not None)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name_or_path"], **model_kwargs)
    print_gpu_memory("模型加载完成后")

    if cfg["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    records = load_sft_jsonl(Path(cfg["data"]["train_path"]))
    logger.info("训练样本数: %d", len(records))
    dataset = build_prompt_completion_dataset(records, tokenizer)

    lora_config = build_lora_config(cfg["lora"])

    if args.dry_run:
        peft_model = get_peft_model(model, lora_config)
        peft_model.print_trainable_parameters()
        run_dry_run(peft_model, tokenizer, dataset, cfg)
        logger.info("dry-run 完成:代码路径正确,未执行真正的多 step 训练、未保存权重。")
        return

    training_cfg = cfg["training"]
    max_steps = training_cfg.get("max_steps", -1)
    warmup_ratio = training_cfg.get("warmup_ratio", 0.0)
    # 装的 trl 版本 SFTConfig 只接受 warmup_steps,不接受 warmup_ratio,这里手动换算。
    # max_steps<=0 时(云端配置按 num_train_epochs 控制,不硬切 max_steps)不能直接
    # 用 max_steps 算,否则 warmup_steps 恒为 0——DeepSpeed 的 WarmupDecayLR 要求
    # warmup_num_steps 必须是正整数,传 0 会直接报错崩溃(2026-08-13 云端首次真正
    # 训练时踩到)。这里按世界大小(多卡)+ 梯度累积 + epoch 数手动估算总 step 数。
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    total_steps_estimate = estimate_total_steps(training_cfg, len(dataset), world_size)
    warmup_steps = max(1, int(total_steps_estimate * warmup_ratio)) if warmup_ratio > 0 else 0
    logger.info(
        "总 step 数估算(用于 warmup 换算): %d,warmup_steps=%d", total_steps_estimate, warmup_steps
    )
    sft_config = SFTConfig(
        output_dir=training_cfg["output_dir"],
        per_device_train_batch_size=training_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        gradient_checkpointing=training_cfg.get("gradient_checkpointing", True),
        num_train_epochs=training_cfg.get("num_train_epochs", 1),
        max_steps=max_steps,
        learning_rate=training_cfg["learning_rate"],
        lr_scheduler_type=training_cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=warmup_steps,
        weight_decay=training_cfg.get("weight_decay", 0.0),
        logging_steps=training_cfg.get("logging_steps", 10),
        save_steps=training_cfg.get("save_steps", 100),
        save_total_limit=training_cfg.get("save_total_limit", 1),
        bf16=training_cfg.get("bf16", False),
        fp16=training_cfg.get("fp16", False),
        seed=training_cfg.get("seed", 42),
        optim=training_cfg.get("optim", "adamw_torch"),
        packing=training_cfg.get("packing", False),
        completion_only_loss=training_cfg.get("completion_only_loss", True),
        max_length=cfg["data"]["max_seq_length"],
        deepspeed=cfg.get("deepspeed_config"),
        report_to="none",  # 我们自己用 CsvSwanlabCallback 统一处理 CSV + swanlab
        dataset_num_proc=1,
    )

    swanlab_run = maybe_init_swanlab(cfg["logging"]["swanlab"])
    callback = CsvSwanlabCallback(Path(cfg["logging"]["csv_log_path"]), swanlab_run)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[callback],
    )

    logger.info("开始训练: max_steps=%s, epochs=%s", sft_config.max_steps, sft_config.num_train_epochs)
    trainer.train()
    print_gpu_memory("训练结束后(本次运行峰值显存)")

    trainer.save_model(training_cfg["output_dir"])
    logger.info("LoRA 权重已保存到 %s", training_cfg["output_dir"])
    logger.info("训练日志 CSV: %s", cfg["logging"]["csv_log_path"])

    if swanlab_run is not None:
        swanlab_run.finish()


if __name__ == "__main__":
    main()

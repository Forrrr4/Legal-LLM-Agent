"""DPO(Direct Preference Optimization)偏好对齐训练入口。

结构上和 train_sft.py 完全对称:同一份脚本通过切换 `--config` 在本地小模型
(单卡、6GB 显存)和云端大模型之间切换,cloud_config 的红线校验逻辑
(不加 --allow-cloud-config/--execute-cloud-training 不允许触发)与 train_sft.py
保持一致,复用 src/training/common.py 里的公共工具函数。

用法:
    # 本地小模型验证(默认路径,允许直接触发)
    python src/training/train_dpo.py --config configs/local_dpo.yaml

    # 只做一次 forward+backward 检查显存/正确性,不做真正训练、不保存权重
    python src/training/train_dpo.py --config configs/local_dpo.yaml --dry-run

    # 云端配置:本地默认不允许直接触发完整训练,仅允许配合 --dry-run 做代码路径校验
    python src/training/train_dpo.py --config configs/cloud_dpo.yaml --dry-run --allow-cloud-config

数据格式:训练文件是 build_dpo_dataset.py 产出的 jsonl,每行
    {"instruction": str, "input": str, "chosen": str, "rejected": str, "meta": {...}}
本脚本内部转换成 trl DPOTrainer 的 prompt/chosen/rejected 格式(prompt 用
chat template 渲染成纯文本,和 train_sft.py 的 build_prompt_completion_dataset
用同样的方式,避免 DPOTrainer 把纯字符串误判为对话格式再套一次模板)。

DPO 训练用 PEFT 的方式:把 peft_config 传给 DPOTrainer,不单独构造/加载参考模型
(ref_model=None)——trl 在检测到 peft_config 时,会在计算参考 logprob 时临时关掉
LoRA adapter,直接用基座模型本身当参考模型,这样不需要在显存里同时放两份 7B/0.5B
模型,更适合本项目的显存约束。
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.common import (
    CsvSwanlabCallback,
    build_lora_config,
    build_quantization_config,
    estimate_total_steps,
    load_config,
    load_jsonl,
    maybe_init_swanlab,
    print_gpu_memory,
)

logger = logging.getLogger("train_dpo")


def build_dpo_dataset(records: list[dict], tokenizer) -> Dataset:
    """把 instruction/input/chosen/rejected 转成 trl DPOTrainer 需要的
    prompt/chosen/rejected 三列纯文本格式。"""
    prompts, chosens, rejecteds = [], [], []
    for r in records:
        instruction = r["instruction"].strip()
        extra_input = (r.get("input") or "").strip()
        user_content = instruction if not extra_input else f"{instruction}\n{extra_input}"
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt)
        chosens.append(r["chosen"].strip())
        rejecteds.append(r["rejected"].strip())
    return Dataset.from_dict({"prompt": prompts, "chosen": chosens, "rejected": rejecteds})


def run_dry_run(model, tokenizer, dataset: Dataset, cfg: dict, peft_config) -> None:
    """只用第一条样本做一次 DPO forward+backward,检查显存/代码路径是否正确,
    不更新参数、不保存权重。做法:临时用极小的 DPOConfig 跑一个 max_steps=1 的
    真实 DPOTrainer.train(),这是最不容易和真实训练路径产生偏差的验证方式
    (DPO 的 loss 计算涉及 chosen/rejected 两份 forward + 参考模型 logprob,
    手写一份简化版容易漏掉真实训练会踩到的坑)。
    """
    print_gpu_memory("dry-run 加载模型后、训练前")

    dry_run_dir = Path(cfg["training"]["output_dir"]) / "_dry_run_tmp"
    dpo_config = DPOConfig(
        output_dir=str(dry_run_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=1,
        learning_rate=cfg["training"]["learning_rate"],
        beta=cfg["training"].get("beta", 0.1),
        max_length=cfg["data"]["max_seq_length"],
        logging_steps=1,
        save_strategy="no",
        bf16=cfg["training"].get("bf16", False),
        fp16=cfg["training"].get("fp16", False),
        report_to="none",
        dataset_num_proc=1,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset.select(range(min(4, len(dataset)))),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    logger.info("dry-run: 1 个 DPO step 的 forward+backward+optimizer.step 均未发生 OOM")
    print_gpu_memory("dry-run 结束后(本次运行峰值显存)")


def validate_cloud_config_paths(cfg: dict) -> None:
    """cloud_config 的『代码路径校验』:不下载/加载真实大模型权重,只校验配置结构
    和云端特有的代码分支,和 train_sft.py 的同名函数保持同样的设计。
    """
    logger.info("cloud_config 校验模式:不下载/加载真实大模型权重,仅校验配置结构与云端特有代码路径")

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
    import json

    with open(ds_path, encoding="utf-8") as f:
        ds_cfg = json.load(f)
    stage = ds_cfg.get("zero_optimization", {}).get("stage")
    if stage != 2:
        raise SystemExit(f"期望 DeepSpeed ZeRO stage=2,实际读到 {stage!r}")
    logger.info("DeepSpeed 配置文件校验通过: %s (ZeRO stage=%s)", ds_path, stage)

    data_path = Path(cfg["data"]["train_path"])
    if not data_path.exists():
        logger.warning("云端 DPO 训练数据 %s 尚不存在,跳过数据格式校验", data_path)
    else:
        records = load_jsonl(data_path)
        sample = records[:50]
        bad = [
            r
            for r in sample
            if not r.get("instruction", "").strip() or not r.get("chosen", "").strip() or not r.get("rejected", "").strip()
        ]
        if bad:
            raise SystemExit(
                f"云端 DPO 训练数据格式校验失败:抽查前 {len(sample)} 条中有 {len(bad)} 条缺少 instruction/chosen/rejected"
            )
        logger.info("云端 DPO 训练数据格式校验通过(抽查前 %d 条): %s", len(sample), data_path)

    logger.info("cloud_config 代码路径校验全部通过。注意:未下载/加载真实大模型权重,不代表真实云端资源占用。")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DPO 偏好对齐训练入口(本地/云端共用)")
    parser.add_argument("--config", type=Path, required=True, help="训练配置 yaml 路径")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只跑 1 个 DPO step 做显存/正确性预检查,不做真正训练、不保存权重",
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
        "占用显存、产生云端计费)。必须显式加上这个参数。",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--local_rank", type=int, default=-1, help=argparse.SUPPRESS)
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
            logger.warning("已加 --execute-cloud-training:即将真正加载大模型权重并开始 DPO 训练,会占用显存、产生云端计费。")
        elif not args.allow_cloud_config:
            raise SystemExit(
                "该配置标记为 cloud_config: true,默认命令不允许直接触发。\n"
                "如果只是想做本地代码路径校验,请显式加上 --allow-cloud-config(并配合 --dry-run)。\n"
                "如果是在云主机上要真正执行训练,请显式加上 --execute-cloud-training。"
            )
        elif not args.dry_run:
            raise SystemExit(
                "红线:--allow-cloud-config 只用于本地代码路径校验,必须配合 --dry-run。\n"
                "如果是在云主机上要真正执行训练,请显式加上 --execute-cloud-training(而不是 --allow-cloud-config)。"
            )

    if cfg.get("cloud_config") and not args.execute_cloud_training:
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
    if torch.cuda.is_available() and not cfg.get("deepspeed_config"):
        model_kwargs["device_map"] = {"": 0}

    logger.info("加载模型: %s (dtype=%s, 4bit=%s)", cfg["model"]["name_or_path"], dtype, quant_cfg is not None)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name_or_path"], **model_kwargs)
    print_gpu_memory("模型加载完成后")

    if cfg["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # 支持从已有的 SFT LoRA 适配器继续训练(SFT -> DPO 链式训练,而不是在没经过 SFT
    # 的基座上从零起一个新 LoRA)。cfg.model.adapter_path 不设置时退化成后一种情况。
    adapter_path = cfg["model"].get("adapter_path")
    lora_config = build_lora_config(cfg["lora"])
    if adapter_path:
        from peft import PeftModel

        logger.info("加载已有 LoRA 适配器并继续训练(SFT -> DPO 链式训练): %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        peft_config = None  # model 已经是 PeftModel,DPOTrainer 会自动用「关闭 adapter」当参考模型
    else:
        peft_config = lora_config

    records = load_jsonl(Path(cfg["data"]["train_path"]))
    logger.info("DPO 训练样本数: %d", len(records))
    dataset = build_dpo_dataset(records, tokenizer)

    if args.dry_run:
        run_dry_run(model, tokenizer, dataset, cfg, peft_config)
        logger.info("dry-run 完成:代码路径正确,未执行真正的多 step 训练、未保存权重。")
        return

    training_cfg = cfg["training"]
    max_steps = training_cfg.get("max_steps", -1)
    warmup_ratio = training_cfg.get("warmup_ratio", 0.0)
    import os

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    total_steps_estimate = estimate_total_steps(training_cfg, len(dataset), world_size)
    warmup_steps = max(1, int(total_steps_estimate * warmup_ratio)) if warmup_ratio > 0 else 0
    logger.info("总 step 数估算(用于 warmup 换算): %d,warmup_steps=%d", total_steps_estimate, warmup_steps)

    dpo_config = DPOConfig(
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
        beta=training_cfg.get("beta", 0.1),
        loss_type=training_cfg.get("loss_type", "sigmoid"),
        logging_steps=training_cfg.get("logging_steps", 10),
        save_steps=training_cfg.get("save_steps", 100),
        save_total_limit=training_cfg.get("save_total_limit", 1),
        bf16=training_cfg.get("bf16", False),
        fp16=training_cfg.get("fp16", False),
        seed=training_cfg.get("seed", 42),
        optim=training_cfg.get("optim", "adamw_torch"),
        max_length=cfg["data"]["max_seq_length"],
        deepspeed=cfg.get("deepspeed_config"),
        report_to="none",
        dataset_num_proc=1,
    )

    swanlab_run = maybe_init_swanlab(cfg["logging"]["swanlab"])
    callback = CsvSwanlabCallback(Path(cfg["logging"]["csv_log_path"]), swanlab_run)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # model 是 PeftModel 或传了 peft_config 时,trl 都会用「关闭 adapter 的基座模型」当参考模型,不用额外常驻一份
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[callback],
    )

    logger.info("开始 DPO 训练: max_steps=%s, epochs=%s", dpo_config.max_steps, dpo_config.num_train_epochs)
    trainer.train()
    print_gpu_memory("训练结束后(本次运行峰值显存)")

    trainer.save_model(training_cfg["output_dir"])
    logger.info("DPO LoRA 权重已保存到 %s", training_cfg["output_dir"])
    logger.info("训练日志 CSV: %s", cfg["logging"]["csv_log_path"])

    if swanlab_run is not None:
        swanlab_run.finish()


if __name__ == "__main__":
    main()

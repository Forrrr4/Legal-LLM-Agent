"""SFT / DPO 训练脚本共用的工具函数(config 加载、LoRA/量化配置构造、显存打印、
CSV+swanlab 日志回调)。抽出来是因为 train_sft.py 和 train_dpo.py 需要完全相同的
这套逻辑,直接复制会产生两份需要同步维护的代码。
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, TaskType
from transformers import TrainerCallback

logger = logging.getLogger("training.common")


def load_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_lora_config(cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=cfg["r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=list(cfg["target_modules"]),
        bias=cfg.get("bias", "none"),
        task_type=TaskType[cfg.get("task_type", "CAUSAL_LM")],
    )


def build_quantization_config(cfg: dict):
    """构造 4bit QLoRA 量化配置;仅在 cfg.enabled=True 时才需要 bitsandbytes,
    本地默认配置不启用,避免强制要求本地装 bitsandbytes(Windows 上安装成本较高)。
    """
    if not cfg.get("enabled"):
        return None
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as e:
        raise RuntimeError(
            "quantization.enabled=true 需要 bitsandbytes,请先 `pip install bitsandbytes`"
        ) from e
    return BitsAndBytesConfig(
        load_in_4bit=cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=getattr(torch, cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
    )


def print_gpu_memory(prefix: str) -> None:
    if not torch.cuda.is_available():
        logger.info("%s: 未检测到 CUDA 设备(CPU 模式,不统计显存)", prefix)
        return
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    peak = torch.cuda.max_memory_allocated() / 1e9
    logger.info(
        "%s: 当前已分配=%.2fGB 已预留=%.2fGB 峰值已分配=%.2fGB", prefix, allocated, reserved, peak
    )


def maybe_init_swanlab(cfg: dict):
    if not cfg.get("enabled", False):
        return None
    try:
        import swanlab
    except ImportError:
        logger.warning("未安装 swanlab,回退到仅写本地 CSV 日志(不影响训练)")
        return None
    try:
        return swanlab.init(
            project=cfg["project"],
            experiment_name=cfg["experiment_name"],
            mode=cfg.get("mode", "local"),
        )
    except Exception as e:  # noqa: BLE001 - 例如未登录/无网络,不能中断训练
        logger.warning("swanlab 初始化失败(%s),回退到仅写本地 CSV 日志", e)
        return None


class CsvSwanlabCallback(TrainerCallback):
    """把 Trainer 的 on_log 事件同时写本地 CSV,如果 swanlab 可用则一并上报。

    swanlab 未安装/初始化失败时 swanlab_run 为 None,只写 CSV,不中断训练
    (CLAUDE.md 第三节要求:swanlab 不可用时 fallback 到本地 CSV/JSON,不能报错中断)。
    """

    def __init__(self, csv_path: Path, swanlab_run):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.swanlab_run = swanlab_run
        self._header_written = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        row = {"step": state.global_step, "epoch": round(state.epoch or 0, 4), **logs}
        write_header = not self._header_written and not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._header_written = True
        if self.swanlab_run is not None:
            try:
                self.swanlab_run.log(logs, step=state.global_step)
            except Exception as e:  # noqa: BLE001 - 上报失败不能影响训练主流程
                logger.warning("swanlab 上报失败(%s),本次仅记录到 CSV", e)


def estimate_total_steps(cfg_training: dict, dataset_len: int, world_size: int) -> int:
    """max_steps 未设置(epoch 驱动)时估算总 step 数,用于把 warmup_ratio 换算成
    warmup_steps。DeepSpeed 的 WarmupDecayLR 在 warmup_num_steps=0 时会直接报错崩溃
    (2026-08-13 云端 SFT 训练首次真正执行时踩到的真实 bug),所以这里必须保证
    max_steps<=0 时也能算出一个 >0 的估算值。
    """
    max_steps = cfg_training.get("max_steps", -1)
    if max_steps and max_steps > 0:
        return max_steps
    steps_per_epoch = max(
        1,
        dataset_len
        // (cfg_training["per_device_train_batch_size"] * world_size * cfg_training["gradient_accumulation_steps"]),
    )
    return steps_per_epoch * cfg_training.get("num_train_epochs", 1)

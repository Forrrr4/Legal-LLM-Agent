"""把 LoRA 权重合并进基座模型,可选再做 AWQ 4bit 量化(推理用,和训练用的
QLoRA/NF4 是两回事——训练量化是为了省显存,推理量化是为了部署时更快更省)。

两步分开做,合并这一步(peft `merge_and_unload`)只需要 transformers+peft,
本地小模型上完全能跑、已经实测过;AWQ 量化需要额外装 `autoawq`,这个包版本
更新滞后、和较新的 transformers/torch 组合经常有依赖冲突(本地这台机器的
torch/transformers 版本比较新,`pip install autoawq` 直接报
`ResolutionImpossible`),所以量化这一步做成可选:装不上 `autoawq` 的环境
(比如这台开发机)可以只做合并、跳过量化,`--quantize` 时如果 `autoawq` 真的
装不上会给出清晰的报错而不是让人一头雾水。

用法:
    # 只合并,不量化(本地已验证可用)
    python src/training/merge_and_quantize.py \\
        --base-model-path D:/models/Qwen2.5-0.5B-Instruct \\
        --adapter-path outputs/local_sft_qwen0.5b \\
        --output-dir outputs/local_sft_qwen0.5b_merged

    # 合并 + AWQ 量化(需要装好 autoawq,7B 规模需要能装下完整 fp16 权重的显存/云端环境)
    python src/training/merge_and_quantize.py \\
        --base-model-path /data/models/Qwen2.5-7B-Instruct \\
        --adapter-path outputs/cloud_sft_qwen7b \\
        --output-dir outputs/cloud_sft_qwen7b_merged \\
        --quantize --awq-output-dir outputs/cloud_sft_qwen7b_awq
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger("merge_and_quantize")


def merge_lora(base_model_path: str, adapter_path: str, output_dir: Path, trust_remote_code: bool = False) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("加载基座模型: %s", base_model_path)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path, dtype=dtype, trust_remote_code=trust_remote_code
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=trust_remote_code)

    logger.info("加载 LoRA 适配器: %s", adapter_path)
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)

    logger.info("合并 LoRA 权重进基座模型(merge_and_unload)")
    merged_model = peft_model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("合并后的完整模型已保存到: %s", output_dir)


def _load_calibration_texts(calib_samples: int) -> list[str]:
    """AWQ 默认的校准数据集(`pileval`,`mit-han-lab/pile-val-backup`)直接从
    huggingface.co 拉取,不走 HF_ENDPOINT 镜像,云主机如果没有直连 huggingface.co
    的网络就会连不上(2026-08-14 云端实测踩到过:`Network is unreachable`)。
    改用本项目自己的法律训练数据(data/processed/sft_train.jsonl)做校准集,
    既避开了这个网络依赖,也让量化校准的分布更贴近法律领域文本(而不是通用英文
    维基百科文本),理论上更适合这个场景。
    """
    import json
    import random

    data_path = Path("data/processed/sft_train.jsonl")
    if not data_path.exists():
        data_path = Path("data/processed/sft_train_local.jsonl")
    texts = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            texts.append(f"{r['instruction']}\n{r.get('input', '')}\n{r['output']}".strip())
    random.seed(42)
    return random.sample(texts, min(calib_samples, len(texts)))


def quantize_awq(merged_model_dir: Path, awq_output_dir: Path, calib_samples: int) -> None:
    try:
        from awq import AutoAWQForCausalLM
    except ImportError as e:
        raise RuntimeError(
            "AWQ 量化需要 `autoawq`,但当前环境装不上(常见原因:autoawq 版本更新滞后,"
            "和较新的 torch/transformers 组合有依赖冲突,`pip install autoawq` 会报"
            "ResolutionImpossible)。建议在一个专门为 autoawq 固定版本的干净环境/"
            "云端环境里做这一步,或者先用 `--quantize` 之外的合并结果做 fp16 部署。"
        ) from e
    from transformers import AutoTokenizer

    logger.info("加载合并后的模型做 AWQ 量化: %s", merged_model_dir)
    model = AutoAWQForCausalLM.from_pretrained(str(merged_model_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(merged_model_dir))

    calib_texts = _load_calibration_texts(calib_samples)

    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    logger.info("开始 AWQ 量化校准(calib_samples=%d),量化配置: %s", len(calib_texts), quant_config)
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_texts, max_calib_samples=len(calib_texts))

    awq_output_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(awq_output_dir))
    tokenizer.save_pretrained(str(awq_output_dir))
    logger.info("AWQ 量化后的模型已保存到: %s", awq_output_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="合并 LoRA 权重 + 可选 AWQ 4bit 量化")
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="合并后 fp16/bf16 完整模型的保存目录")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--quantize", action="store_true", help="额外做一次 AWQ 4bit 量化(需要装 autoawq)")
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="跳过合并步骤,直接对 --output-dir 里已经合并好的模型做量化"
        "(配合 --quantize 使用,避免合并失败/中断后要重新跑一遍耗时的合并步骤)",
    )
    parser.add_argument("--awq-output-dir", type=Path, default=None, help="--quantize 时量化后模型的保存目录")
    parser.add_argument("--calib-samples", type=int, default=128, help="AWQ 量化校准用的样本数")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.skip_merge:
        logger.info("--skip-merge:跳过合并步骤,直接使用 %s 里已有的模型", args.output_dir)
    else:
        merge_lora(args.base_model_path, args.adapter_path, args.output_dir, args.trust_remote_code)

    if args.quantize:
        awq_output_dir = args.awq_output_dir or args.output_dir.parent / f"{args.output_dir.name}_awq"
        quantize_awq(args.output_dir, awq_output_dir, args.calib_samples)


if __name__ == "__main__":
    main()

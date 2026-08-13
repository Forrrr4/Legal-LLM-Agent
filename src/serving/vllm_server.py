"""启动 vLLM 的 OpenAI 兼容推理服务(生产/云端部署用)。

只是 `vllm serve` 命令行的一层薄封装,把参数用 argparse 统一管理、不硬编码路径,
方便和 Dockerfile.serve / api.py(通过 --backend-url 指向这里)配合使用。

**本地 Windows 开发机注意**:vLLM 官方主要支持 Linux + NVIDIA GPU,Windows 上
通常装不上/跑不起来,这是本项目"本地用小模型走 api.py 的 LocalTransformersBackend
直连、云端/Docker(Linux)才用 vllm_server.py"这个架构选择的直接原因,不是遗漏。
本脚本提供 --dry-run,在装不了 vllm 的机器上也能验证参数拼接逻辑本身没问题。

用法(Linux/Docker/云端):
    python src/serving/vllm_server.py --model /data/models/Qwen2.5-7B-Instruct \\
        --port 8000 --tensor-parallel-size 1 --max-model-len 4096

用法(本地/CI,仅验证命令拼接,不需要装 vllm):
    python src/serving/vllm_server.py --model D:/models/Qwen2.5-0.5B-Instruct --dry-run
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys

logger = logging.getLogger("vllm_server")


def build_vllm_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "vllm",
        "serve",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
    ]
    if args.max_model_len:
        argv += ["--max-model-len", str(args.max_model_len)]
    if args.served_model_name:
        argv += ["--served-model-name", args.served_model_name]
    if args.dtype:
        argv += ["--dtype", args.dtype]
    if args.quantization:
        argv += ["--quantization", args.quantization]
    if args.extra_args:
        argv += args.extra_args.split()
    return argv


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动 vLLM OpenAI 兼容推理服务")
    parser.add_argument("--model", required=True, help="模型路径或 HF repo id")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--served-model-name", default=None, help="OpenAI 接口里返回的 model 字段名,默认用 --model 路径本身")
    parser.add_argument("--dtype", default=None, help="如 bfloat16、float16;不传交给 vllm 自动推断")
    parser.add_argument("--quantization", default=None, help="如 awq;配合 merge_and_quantize.py 产出的量化权重使用")
    parser.add_argument("--extra-args", default=None, help="透传给 `vllm serve` 的额外原始参数字符串")
    parser.add_argument("--dry-run", action="store_true", help="只打印拼好的命令,不真正启动(不需要装 vllm)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    argv = build_vllm_argv(args)
    logger.info("vLLM 启动命令: %s", " ".join(argv))

    if args.dry_run:
        logger.info("--dry-run:只校验参数拼接,不真正启动服务")
        return

    if shutil.which("vllm") is None:
        raise SystemExit(
            "找不到 `vllm` 可执行文件。vLLM 主要支持 Linux + NVIDIA GPU,如果这是本地 Windows "
            "开发机,请改用 --dry-run 只验证参数,真正的服务部署放到 Docker/云端(见 docker/Dockerfile.serve)。"
        )

    # 用 execvp 直接替换当前进程,而不是 subprocess 起子进程:容器场景下让 vllm serve
    # 成为 PID 1,信号(SIGTERM 优雅退出等)能直接传给它,不需要额外的进程转发逻辑。
    os.execvp(argv[0], argv)  # noqa: S606 - 命令来自本脚本自己拼接的参数,不接受任意外部输入拼接


if __name__ == "__main__":
    sys.exit(main() or 0)

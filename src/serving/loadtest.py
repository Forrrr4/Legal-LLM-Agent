"""api.py 的简单并发压测脚本(手写版,不依赖 locust,见 CLAUDE.md Phase 5 验收标准
"用 locust 或手写并发请求脚本"二选一)。

用固定数量的问题、指定并发数向 /ask 发请求,统计延迟分布(p50/p95/p99)和整体 QPS,
输出到控制台 + 一份 JSON 报告。

用法:
    python src/serving/loadtest.py --base-url http://localhost:8080 --concurrency 4 --total-requests 20
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logger = logging.getLogger("loadtest")

SAMPLE_QUESTIONS = [
    "劳动合同到期不续签，公司需要支付经济补偿金吗？",
    "邻居家的树枝伸到我家院子里，我可以自己砍掉吗？",
    "网上买到假货，商家不承认怎么办？",
    "醉驾会被判刑吗？量刑标准是什么？",
    "房东提前解除租房合同，押金能要回来吗？",
]


def send_one(base_url: str, question: str, timeout: float) -> dict:
    import requests

    start = time.perf_counter()
    try:
        resp = requests.post(f"{base_url}/ask", json={"question": question}, timeout=timeout)
        elapsed_ms = (time.perf_counter() - start) * 1000
        ok = resp.status_code == 200
        return {"ok": ok, "status_code": resp.status_code, "client_latency_ms": elapsed_ms}
    except Exception as e:  # noqa: BLE001 - 压测场景下网络异常算作一次失败请求,不中断整体统计
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {"ok": False, "error": str(e), "client_latency_ms": elapsed_ms}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def run_loadtest(base_url: str, concurrency: int, total_requests: int, timeout: float) -> dict:
    questions = [SAMPLE_QUESTIONS[i % len(SAMPLE_QUESTIONS)] for i in range(total_requests)]
    results = []
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(send_one, base_url, q, timeout) for q in questions]
        for fut in as_completed(futures):
            results.append(fut.result())
    wall_seconds = time.perf_counter() - wall_start

    latencies = [r["client_latency_ms"] for r in results]
    ok_count = sum(1 for r in results if r["ok"])
    report = {
        "base_url": base_url,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "success": ok_count,
        "failed": total_requests - ok_count,
        "wall_seconds": round(wall_seconds, 3),
        "qps": round(total_requests / wall_seconds, 3) if wall_seconds > 0 else 0.0,
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "p99": round(percentile(latencies, 0.99), 1),
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
    }
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="api.py 的简单并发压测脚本")
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--total-requests", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/loadtest_report.json"))
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    report = run_loadtest(args.base_url, args.concurrency, args.total_requests, args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(
        "压测完成: QPS=%.2f p50=%.0fms p95=%.0fms p99=%.0fms 成功=%d/%d 报告=%s",
        report["qps"],
        report["latency_ms"]["p50"],
        report["latency_ms"]["p95"],
        report["latency_ms"]["p99"],
        report["success"],
        report["total_requests"],
        args.output,
    )


if __name__ == "__main__":
    main()

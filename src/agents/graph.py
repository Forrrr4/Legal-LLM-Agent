"""LangGraph 状态机:把 router / retrieval / answer / verification 四个 agent
串成一个法律问答 pipeline。

流程:
    START -> router --route=="reject"--> reject_node -> END
                  \\--route=="legal_qa"--> retrieval -> answer -> verification -> END

reject 分支就是 CLAUDE.md Phase 6 要求的"至少一个 fallback(拒答/转人工)分支":
问题不合法/不在服务范围/涉及不安全意图时,不进入检索/生成流程,直接返回一段
固定的拒答/转人工提示。

用法(命令行 demo,打印每个 agent 的中间输出):
    python src/agents/graph.py --question "偷东西一般会怎么判？"
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langgraph.graph import END, START, StateGraph

from src.agents.answer_agent import answer_node
from src.agents.retrieval_agent import retrieval_node
from src.agents.router_agent import router_node
from src.agents.state import AgentState
from src.agents.verification_agent import verification_node

logger = logging.getLogger("agents.graph")


def reject_node(state: AgentState) -> dict:
    reason = state.get("reject_reason", "问题超出本系统服务范围")
    final_answer = f"抱歉，本系统暂时无法回答这个问题（{reason}）。如需帮助，建议咨询专业律师或拨打当地法律援助热线。"
    logger.info("[reject] %s", reason)
    return {"final_answer": final_answer, "verification_passed": False}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("answer", answer_node)
    graph.add_node("verification", verification_node)
    graph.add_node("reject", reject_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda s: s["route"], {"legal_qa": "retrieval", "reject": "reject"})
    graph.add_edge("retrieval", "answer")
    graph.add_edge("answer", "verification")
    graph.add_edge("verification", END)
    graph.add_edge("reject", END)

    return graph.compile()


def run_and_print(question: str) -> dict:
    """跑一遍完整 pipeline,打印每个 agent 的中间输出,返回最终 state。"""
    app = build_graph()
    final_state: dict = {}
    print(f"【问题】{question}\n")
    for step_output in app.stream({"question": question}):
        for node_name, node_result in step_output.items():
            print(f"--- [{node_name}] ---")
            for k, v in node_result.items():
                print(f"  {k}: {v}")
            print()
            final_state.update(node_result)
    print("【最终回答】")
    print(final_state.get("final_answer", "(无)"))
    return final_state


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="法律问答 Multi-Agent 端到端 demo")
    parser.add_argument("--question", required=True)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_and_print(args.question)


if __name__ == "__main__":
    main()

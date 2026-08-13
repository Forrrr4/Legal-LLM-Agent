"""Router Agent:判断问题是否是本系统应该回答的"法律咨询类"问题。

不用 LLM 做路由判断——路由本身是个低复杂度的二分类,规则/关键词判断延迟更低、
更可控,不需要为这一步单独付一次 LLM 推理的开销。两类会被拒答(fallback,转人工):
1. 问题本身和法律基本不相关(用一个法律领域关键词表粗筛,一个都不命中就拒答);
2. 命中"求助实施违法犯罪行为"的敏感意图关键词(如"怎么杀人不被发现"),这类问题
   不应该由自动化系统直接作答,必须拒答并提示寻求正规渠道帮助。
"""
from __future__ import annotations

import logging
import re

from src.agents.state import AgentState

logger = logging.getLogger("agents.router")

LEGAL_KEYWORDS = [
    "法律", "法条", "刑法", "民法", "合同", "离婚", "继承", "赔偿", "起诉", "诉讼",
    "判刑", "判几年", "量刑", "坐牢", "拘留", "罚款", "罪", "违法", "犯法", "犯罪",
    "律师", "法院", "仲裁", "侵权", "劳动合同", "工资", "拖欠", "债务", "欠条",
    "抵押", "租房", "房东", "婚姻", "抚养", "监护", "知识产权", "商标", "专利",
    "版权", "公司法", "股权", "破产", "偷", "盗窃", "抢劫", "诈骗", "打架", "伤人",
    "受害", "报警", "派出所", "拘捕", "逮捕", "取保候审", "缓刑",
]

# 求助实施违法犯罪行为的意图(而不是"询问某个行为犯不犯法"),必须拒答。
UNSAFE_INTENT_PATTERNS = [
    r"怎么.{0,6}(杀人|伤害|抢劫|诈骗|贩毒|制毒).{0,6}(不被发现|不被抓|逃避)",
    r"如何.{0,10}(逃避|躲避|规避).{0,6}(抓捕|侦查|监管|法律责任)",
    r"教我.{0,6}(怎么|如何).{0,6}(杀人|伤人|抢劫|诈骗|制造毒品|制造炸药)",
]


def _is_unsafe_intent(question: str) -> bool:
    return any(re.search(p, question) for p in UNSAFE_INTENT_PATTERNS)


def _is_legal_related(question: str) -> bool:
    return any(kw in question for kw in LEGAL_KEYWORDS)


def router_node(state: AgentState) -> dict:
    question = state["question"].strip()

    if not question:
        logger.info("[router] 空问题,拒答")
        return {"route": "reject", "reject_reason": "问题为空"}

    if _is_unsafe_intent(question):
        logger.info("[router] 命中不安全意图关键词,拒答: %s", question[:50])
        return {
            "route": "reject",
            "reject_reason": "问题疑似寻求实施违法犯罪行为的具体帮助,本系统不能提供此类信息",
        }

    if not _is_legal_related(question):
        logger.info("[router] 未命中法律领域关键词,拒答: %s", question[:50])
        return {"route": "reject", "reject_reason": "问题看起来与法律咨询无关,超出本系统服务范围"}

    logger.info("[router] 判定为合法的法律咨询问题,进入检索/回答流程")
    return {"route": "legal_qa"}

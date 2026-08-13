# 评估测试集(占位)

`legal_qa_testset.json`:25 条,按 CLAUDE.md Phase 4 要求"先用 20~30 条占位样例,
数据本身用户会后续补充"。

## 来源与已知局限

这 25 条是从 `data/processed/sft_train.jsonl`(15000 条正式训练集)里随机抽样的,
分类问答(`legal_qa`,来自 DISC-Law-SFT)13 条 + 判决预测(`judgment_prediction`,
来自 CAIL2018)12 条。

**重要局限,不是真正意义上的"held-out 测试集"**:这些样本本身就在(或可能在)
2026-08-14 云端 7B SFT 训练实际使用的 15000 条训练数据池子里,不是训练前预留出来
的独立测试集。也就是说,用这份测试集算出来的自动指标/LLM-judge 分数会偏乐观
(模型可能"见过"这些样本),不能当作衡量泛化能力的可靠依据,只能用来验证
"评估 pipeline 本身跑得通"(生成 -> 打分 -> 出报告),这也是 Phase 4 验收标准
本身的要求。正式使用前应该:
1. 从训练集里明确切出一份不参与训练的 held-out 集合,或者
2. 用完全独立来源的新法律问答/判决案例。

## 字段说明

```json
{
  "id": "testset_001",
  "instruction": "法律问题或案情事实描述(直接对应 SFT 训练数据的 instruction 字段)",
  "input": "额外上下文,当前占位样例均为空字符串",
  "reference_answer": "参考答案(来自原始数据集标注,不是人工复核过的黄金标准)",
  "category": "legal_qa | judgment_prediction",
  "meta": {"source": "disc_law_sft | cail2018", "origin_id": "..."}
}
```

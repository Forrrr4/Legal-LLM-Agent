"""src/data_processing 的单测:clean.py 与 build_sft_dataset.py。

用合成的小样例(不依赖 data/raw 下的真实下载数据),覆盖:
- 格式校验 / 长度过滤 / 敏感词过滤 / MinHash 近似去重
- DISC-Law-SFT、CAIL2018-Small 两种 schema 到 instruction/input/output 的转换
- 端到端:clean() -> build() 全流程跑通,产出条数符合预期
"""
import json

from src.data_processing import build_sft_dataset as bsd
from src.data_processing import clean as clean_mod


# ---------------------------------------------------------------------------
# clean.py
# ---------------------------------------------------------------------------


def test_source_schema_validate_disc_law():
    schema = clean_mod.SOURCE_SCHEMAS["disc_law_sft"]
    assert schema.validate({"id": "1", "input": "问题", "output": "答案"})
    assert not schema.validate({"id": "1", "input": "", "output": "答案"})  # 空字符串
    assert not schema.validate({"id": "1", "input": "问题"})  # 缺 output
    assert not schema.validate("not a dict")


def test_source_schema_validate_cail2018():
    schema = clean_mod.SOURCE_SCHEMAS["cail2018"]
    valid = {
        "fact": "案件事实……",
        "meta": {"accusation": ["盗窃"], "relevant_articles": [264]},
    }
    assert schema.validate(valid)
    missing_nested = {"fact": "案件事实……", "meta": {"accusation": ["盗窃"]}}
    assert not schema.validate(missing_nested)  # 缺 meta.relevant_articles


def test_filter_by_length():
    schema = clean_mod.SOURCE_SCHEMAS["disc_law_sft"]
    records = [
        {"id": "1", "input": "短", "output": "太短了不要"},  # 总长度很短
        {"id": "2", "input": "这是一个长度适中的问题" * 3, "output": "这是一个长度适中的答案" * 3},
    ]
    kept = clean_mod.filter_by_length(records, schema, min_len=20, max_len=1000)
    assert len(kept) == 1
    assert kept[0]["id"] == "2"


def test_filter_by_sensitive_words():
    schema = clean_mod.SOURCE_SCHEMAS["disc_law_sft"]
    records = [
        {"id": "1", "input": "正常法律问题", "output": "正常回答"},
        {"id": "2", "input": "微信加我赌 大小", "output": "回答"},
    ]
    kept = clean_mod.filter_by_sensitive_words(records, schema, ["微信加我赌"])
    assert len(kept) == 1
    assert kept[0]["id"] == "1"


def test_dedup_by_minhash_drops_near_duplicates():
    schema = clean_mod.SOURCE_SCHEMAS["disc_law_sft"]
    base_output = "盗窃罪是指以非法占有为目的秘密窃取公私财物数额较大的行为，依据刑法第二百六十四条处理。"
    records = [
        {"id": "1", "input": "什么是盗窃罪", "output": base_output},
        {"id": "2", "input": "什么是盗窃罪", "output": base_output},  # 完全重复
        {"id": "3", "input": "什么是抢劫罪", "output": "抢劫罪是指以暴力、胁迫等方法抢劫公私财物的行为。"},
    ]
    kept = clean_mod.dedup_by_minhash(records, schema, threshold=0.8)
    kept_ids = {r["id"] for r in kept}
    assert "3" in kept_ids
    assert len(kept) == 2  # 第 2 条应被判定为近重复而丢弃


def test_clean_end_to_end(tmp_path):
    input_path = tmp_path / "raw.jsonl"
    records = [
        {"id": "1", "input": "什么是缓刑", "output": "缓刑是指对判处一定刑罚的犯罪分子暂缓执行原判刑罚的一种制度。"},
        {"id": "2", "input": "什么是缓刑", "output": "缓刑是指对判处一定刑罚的犯罪分子暂缓执行原判刑罚的一种制度。"},
        {"id": "3", "input": "", "output": "格式不合法，应被过滤"},
        {"id": "4", "input": "短", "output": "短"},
        {"id": "5", "input": "微信加我赌大小", "output": "正常回答内容长度也足够长凑数字数"},
        {"id": "6", "input": "什么是取保候审", "output": "取保候审是刑事诉讼中的一种强制措施，犯罪嫌疑人提供担保人或者交纳保证金。"},
    ]
    with open(input_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    output_path = tmp_path / "clean.jsonl"
    stats = clean_mod.clean(
        input_path=input_path,
        output_path=output_path,
        source="disc_law_sft",
        min_len=10,
        max_len=1000,
        sensitive_words_file=clean_mod.DEFAULT_SENSITIVE_WORDS_FILE,
        dedup_threshold=0.8,
    )

    assert stats["raw"] == 6
    assert stats["after_format_check"] == 5  # 去掉 id=3
    assert output_path.exists()
    out_records = clean_mod.load_jsonl(output_path)
    assert len(out_records) == stats["after_dedup"]
    assert stats["after_dedup"] < stats["after_format_check"]  # 至少去掉了一条近重复


# ---------------------------------------------------------------------------
# build_sft_dataset.py
# ---------------------------------------------------------------------------


def test_convert_disc_law_sft_filters_empty():
    records = [
        {"id": "1", "input": "问题一", "output": "答案一"},
        {"id": "2", "input": "", "output": "答案二"},
        {"id": "3", "input": "问题三", "output": ""},
    ]
    converted = bsd.convert_disc_law_sft(records)
    assert len(converted) == 1
    item = converted[0]
    assert item["instruction"] == "问题一"
    assert item["input"] == ""
    assert item["output"] == "答案一"
    assert item["meta"]["source"] == "disc_law_sft"


def test_format_term_variants():
    assert bsd._format_term({"death_penalty": True}) == "死刑"
    assert bsd._format_term({"life_imprisonment": True}) == "无期徒刑"
    assert bsd._format_term({"imprisonment": 0}) == "免予刑事处罚或适用非监禁刑"
    assert bsd._format_term({"imprisonment": 8}) == "有期徒刑8个月"
    assert bsd._format_term({"imprisonment": 14}) == "有期徒刑1年2个月"
    assert bsd._format_term({"imprisonment": 24}) == "有期徒刑2年"


def test_format_cail_output_dedups_articles():
    meta = {
        "accusation": ["盗窃", "盗窃"],
        "relevant_articles": [264, 264],
        "term_of_imprisonment": {"imprisonment": 6},
        "punish_of_money": 1000,
    }
    output = bsd._format_cail_output(meta)
    assert output.count("第264条") == 1
    assert output.count("盗窃") == 1
    assert "罚金人民币1000元" in output


def test_convert_cail2018_builds_valid_triplet():
    records = [
        {
            "fact": "被告人张某盗窃他人财物价值1000元。",
            "meta": {
                "accusation": ["盗窃"],
                "relevant_articles": [264],
                "term_of_imprisonment": {"imprisonment": 6},
                "punish_of_money": 0,
            },
        },
        {"fact": "缺 accusation 的记录", "meta": {}},
    ]
    converted = bsd.convert_cail2018(records)
    assert len(converted) == 1
    item = converted[0]
    assert item["instruction"] == bsd.CAIL_INSTRUCTION
    assert item["input"] == records[0]["fact"]
    assert "盗窃" in item["output"]
    assert item["meta"]["source"] == "cail2018"


def test_build_end_to_end(tmp_path):
    disc_path = tmp_path / "disc.jsonl"
    cail_path = tmp_path / "cail.jsonl"

    disc_records = [
        {"id": f"d{i}", "input": f"法律问题{i}", "output": f"法律回答{i}"} for i in range(5)
    ]
    cail_records = [
        {
            "fact": f"案件事实描述{i}",
            "meta": {
                "accusation": ["盗窃"],
                "relevant_articles": [264],
                "term_of_imprisonment": {"imprisonment": 6 + i},
                "punish_of_money": 0,
            },
        }
        for i in range(5)
    ]

    with open(disc_path, "w", encoding="utf-8") as f:
        for r in disc_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(cail_path, "w", encoding="utf-8") as f:
        for r in cail_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    output_path = tmp_path / "sft.jsonl"
    stats = bsd.build(
        disc_law_input=disc_path,
        cail2018_input=cail_path,
        output=output_path,
        sample_size=6,
        seed=0,
    )

    assert stats["converted"] == 10
    assert stats["valid"] == 10
    assert stats["final_sampled"] == 6
    out_records = bsd.load_jsonl(output_path)
    assert len(out_records) == 6
    for r in out_records:
        assert r["instruction"].strip()
        assert r["output"].strip()
        assert set(r.keys()) == {"instruction", "input", "output", "meta"}


def test_build_with_no_sources_yields_empty_output(tmp_path):
    """build() 本身允许两个来源都不传(空结果);CLI 层的 main() 才强制要求至少一个来源。"""
    output_path = tmp_path / "empty.jsonl"
    stats = bsd.build(
        disc_law_input=None,
        cail2018_input=None,
        output=output_path,
        sample_size=None,
        seed=0,
    )
    assert stats["final_sampled"] == 0
    assert output_path.exists()
    assert bsd.load_jsonl(output_path) == []

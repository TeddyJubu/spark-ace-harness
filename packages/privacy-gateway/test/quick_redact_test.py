"""Quick test for single record redaction."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.config import Settings
from privacy_gateway.runtime import build_service


async def main():
    text = """国开博裕股东减持事件对应的减持部分占总股本比例是什么？原标题：金域医学(52.140,-1.16,-2.18%)(603882.SH)再创历史新高后小幅回调 国开博裕持续减持    来源：格隆汇
格隆汇9月17日丨早盘一度再创历史新高53.68元的金域医学(603882.SH)目前处于小幅下跌中，现报51.96元，跌2.51%，暂成交1.87亿元，最新总市值237.92亿元。金域医学(603882.SH)9月11日发公告称，2019年3月4日至2019年9月10日期间，持股5%以上的股东国开博裕通过集中竞价与大宗交易的方式累计减持公司股份2694.7595万股，占公司总股本5.89%。此次权益变动后，国开博裕持有公司股份3917.9683万股，占公司总股本8.56%。金域医学是一家专业从事第三方医学检验及病理诊断业务的独立医学实验室，主营业务为向各类医疗机构(包括医院、妇幼保健院、卫生院等)提供医学检验及病理诊断外包服务。公司2018年年报显示的主营构成中，医学诊断服务占比为93.59%。"""

    print("原文本:")
    print("=" * 80)
    print(text)
    print("=" * 80)
    print(f"\n文本长度: {len(text)} 字符\n")

    # Build service
    settings = Settings.load()
    dictionary_path = Path(__file__).resolve().parents[1] / "policies" / "dictionary.example.yaml"
    service, detectors = build_service(settings, dictionary_path=dictionary_path)
    print(f"已启用检测器: {', '.join(sorted(detectors))}\n")

    # Redact
    result = await service.redact(
        text,
        tenant="default",
        request_id="test-sample-1",
    )

    print("脱敏结果:")
    print("=" * 80)
    print(result.body["redacted_text"])
    print("=" * 80)

    print(f"\n检测摘要:")
    print(f"  发现数量: {result.body['summary']['finding_count']}")
    print(f"  耗时: {result.body['summary']['latency_ms']}ms")
    print(f"  标签分布: {result.body['summary']['by_label']}")

    if result.body["findings"]:
        print(f"\n详细发现:")
        for finding in result.body["findings"][:10]:
            original = text[finding["start"]:finding["end"]]
            print(f"  - [{finding['label']}] '{original}' (严重度: {finding['severity']}, 来源: {finding['detectors']})")

    await service.close()


if __name__ == "__main__":
    asyncio.run(main())

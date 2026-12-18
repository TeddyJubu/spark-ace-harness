"""Model-only SDK example. Requires the local extra and an external full base."""
import argparse
import asyncio
import json
from privacy_inference import ModelClient, restore
from privacy_inference.embedded import EmbeddedBackend


async def main(args):
    backend = EmbeddedBackend(args.base_model, args.model_package, device=args.device)
    async with ModelClient(backend) as model:
        text = '合成演示：联系人张三，个人邮箱 zhangsan@example.com。'
        result = await model.redact(text)
        assert restore(result['redacted_text'], result['replacement_map']) == text
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--model-package', required=True)
    parser.add_argument('--device', default='auto')
    asyncio.run(main(parser.parse_args()))

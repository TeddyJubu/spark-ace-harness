"""Unified CLI. Model-only and help paths do not import the Harness or Torch."""
import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

from .configuration import add_backend_arguments, backend_overrides, client_from_options, load_options
from .rendering import restore


def parser(default_pipeline='harness'):
    p = argparse.ArgumentParser(description='Spark 1.7B paired LoRA/head recognition and redaction')
    p.set_defaults(default_pipeline=default_pipeline)
    p.add_argument('command', choices=['recognize','redact','restore','verify','serve'])
    p.add_argument('--config', type=Path)
    p.add_argument('--pipeline', choices=['harness','model_only'])
    add_backend_arguments(p)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--text')
    source.add_argument('--input', type=Path)
    p.add_argument('--format', choices=['text','jsonl'], default='text')
    p.add_argument('--output', type=Path)
    p.add_argument('--mapping', type=Path)
    p.add_argument('--tenant', default='default')
    p.add_argument('--no-amount-generalization', action='store_true')
    p.add_argument('--full-base-hash', action='store_true')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=18320)
    return p


def options_for(args):
    return load_options(args.config, default_pipeline=args.default_pipeline, overrides={
        **backend_overrides(args), 'pipeline': args.pipeline})


def inputs(args):
    if args.text is not None:
        if args.format == 'jsonl':
            raise ValueError('--text is a literal text, not JSONL')
        return [dict(id='input-1', text=args.text)]
    content = args.input.read_text('utf-8-sig') if args.input else sys.stdin.read()
    if args.format == 'text':
        return [dict(id='input-1', text=content)]
    rows = []
    for number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict) or set(row) - {'id','text'} or not isinstance(row.get('text'), str)
                or ('id' in row and not isinstance(row['id'], str))):
            raise ValueError(f'Input line {number} requires text and optional string id only')
        rows.append(dict(id=row.get('id', f'input-{number}'), text=row['text']))
    return rows


def write_results(rows, output):
    value = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(value, encoding='utf-8')
    else:
        sys.stdout.write(value)


def harness_from_options(options, *, span_backend=None, progress=None):
    from privacy_gateway.config import Settings
    from privacy_gateway.runtime import build_service
    s = Settings.load(options['config_path'])
    s = replace(s, local_llm_backend=options['backend'],
        local_llm_base_url=options['base_url'], local_llm_model=options['model'],
        local_llm_api_key=options['api_key'], local_llm_device=options['device'],
        local_llm_engine=options['engine'], local_llm_cpu_threads=options['cpu_threads'],
        local_llm_prefix_cache=options['prefix_cache'], local_llm_warmup=options['warmup'],
        local_llm_native_runtime=Path(options['native_runtime']) if options['native_runtime'] else None,
        local_llm_tokenizer_path=Path(options['tokenizer_path']) if options['tokenizer_path'] else None,
        local_llm_base_model_path=Path(options['base_model_path']) if options['base_model_path'] else None,
        local_llm_model_package_path=Path(options['model_package_path']) if options['model_package_path'] else None)
    return build_service(s, span_backend=span_backend, progress=progress)[0]


async def run(args):
    if args.command == 'restore':
        if not args.mapping:
            raise ValueError('restore requires --mapping pointing to one redaction JSON result')
        data = json.loads(args.mapping.read_text('utf-8-sig'))
        mapping = data.get('replacement_map', data)
        write_results([dict(id=r['id'], text=restore(r['text'], mapping)) for r in inputs(args)], args.output)
        return 0
    options = options_for(args)
    if args.command == 'verify':
        from .manifest import load_manifest, validate_base
        if not options['model_package_path']:
            raise ValueError('verify requires --model-package')
        m = load_manifest(options['model_package_path'])
        result = dict(status='passed', model=m['model_id'], model_package_files_verified=True)
        if options['base_model_path']:
            if options['engine'] == 'llama_cpp':
                from .runtime.native import validate_native_assets

                if not options['native_runtime']:
                    raise ValueError('Native asset verification requires --native-runtime')
                result['base'] = validate_native_assets(
                    options['base_model_path'], weights_dir=options['model_package_path'],
                    native_runtime=options['native_runtime'], tokenizer_dir=options['tokenizer_path'],
                )
            else:
                result['base'] = validate_base(options['base_model_path'], m, full_weights=args.full_base_hash)
        write_results([result], args.output)
        return 0
    records = inputs(args)  # Validate all inputs before loading a multi-GB model.
    use_harness = args.command == 'redact' and options['pipeline'] == 'harness'
    processor = harness_from_options(options) if use_harness else client_from_options(options)
    output = []
    try:
        for row in records:
            tick = time.perf_counter()
            if use_harness:
                kwargs = {'amount_generalization': None} if args.no_amount_generalization else {}
                result = (await processor.redact(row['text'], tenant=args.tenant, request_id=row['id'], **kwargs)).body
            elif args.command == 'redact':
                result = await processor.redact(row['text'])
            else:
                result = dict(entities=await processor.recognize(row['text']))
            output.append(dict(result, id=row['id'], pipeline='harness' if use_harness else 'model_only',
                               backend=options['backend'], elapsed_seconds=time.perf_counter() - tick))
    finally:
        await processor.close()
    write_results(output, args.output)
    return 0


def main(argv=None, *, default_pipeline='harness'):
    args = parser(default_pipeline).parse_args(argv)
    try:
        if args.command == 'serve':
            from .server import serve
            serve(options_for(args), host=args.host, port=args.port)
            return 0
        return asyncio.run(run(args))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1

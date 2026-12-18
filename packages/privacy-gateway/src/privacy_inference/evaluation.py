"""Offline, per-document scoring with explicit occurrence and unique-value metrics."""
from .protocol import validate_entities


def rates(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, support=tp + fn,
        precision=tp / (tp + fp) if tp + fp else 0.,
        recall=tp / (tp + fn) if tp + fn else 0.,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)


def score(gold, predictions):
    if len(gold) != len(predictions) or len({r['id'] for r in gold}) != len(gold):
        raise ValueError('Scoring requires equal counts and unique gold IDs')
    pred = {r['id']: r for r in predictions}
    if len(pred) != len(predictions) or set(pred) != {r['id'] for r in gold}:
        raise ValueError('Prediction IDs must match every gold ID exactly once')
    counts = {k: [0, 0, 0] for k in ['span', 'entity_list_raw', 'entity_list_trim']}
    chars = dict(gold=0, predicted=0, missed=0, extra=0)
    correct = failures = 0
    for row in gold:
        value = pred[row['id']]
        if 'text' in value and value['text'] != row['text']:
            raise ValueError('Prediction and gold text must match')
        gs = validate_entities(row['text'], row['entities'], flat=False)
        ps = validate_entities(row['text'], value.get('entities', value.get('predictions', [])), flat=False)
        failed = bool(value.get('error'))
        failures += failed
        for mode in counts:
            def keys(items):
                if mode == 'span':
                    return {(e['label'], e['start'], e['end']) for e in items}
                return {(e['label'], e['text'].strip() if mode.endswith('trim') else e['text']) for e in items}
            g, p = keys(gs), keys(ps)
            for i, n in enumerate((len(g & p), len(p - g), len(g - p))):
                counts[mode][i] += n
            if mode == 'span':
                correct += not failed and g == p
        def covered(items):
            result = set()
            for e in items:
                result.update(range(e['start'], e['end']))
            return result
        g, p = covered(gs), covered(ps)
        chars['gold'] += len(g); chars['predicted'] += len(p)
        chars['missed'] += len(g - p); chars['extra'] += len(p - g)
    return dict(records=len(gold), failed_records=failures, fully_correct_records=correct,
        fully_correct_rate=correct / len(gold) if gold else 0., characters=chars,
        **{k: rates(*v) for k, v in counts.items()})


def _read_rows(path, *, gold=False):
    from pathlib import Path
    import json
    import zipfile
    path = Path(path)
    if gold and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('/9000条_原文与标注.jsonl')]
            if len(names) != 1:
                raise ValueError('ZIP must contain one frozen 9000条_原文与标注.jsonl file')
            text = archive.read(names[0]).decode('utf-8-sig')
    else:
        text = path.read_text('utf-8-sig')
    return [json.loads(line) for line in text.splitlines() if line.strip()]


async def _predict(gold, options):
    from .configuration import client_from_options
    from .cli import harness_from_options
    use_harness = options['pipeline'] == 'harness'
    processor = harness_from_options(options) if use_harness else client_from_options(options)
    output = []
    try:
        if (options['backend'] == 'embedded' and options['engine'] == 'llama_cpp'
                and any(row['text'] for row in gold)):
            # Missing or incompatible assets prevent an evaluation from starting.
            await (processor if use_harness else processor.backend).start()
        for row in gold:
            try:
                if use_harness:
                    body = (await processor.redact(row['text'], tenant='default', request_id=row['id'],
                                                   amount_generalization=None)).body
                    entities = [dict(start=e['start'],end=e['end'],label=e['label'],
                                     text=row['text'][e['start']:e['end']])
                                for e in body['findings'] if e['action']=='mask']
                else:
                    entities = await processor.recognize(row['text'])
                output.append(dict(id=row['id'],entities=entities,error=None))
            except Exception:
                output.append(dict(id=row['id'],entities=[],error='execution_failed'))
    finally:
        await processor.close()
    return output


def main(argv=None):
    import argparse
    import asyncio
    import json
    from pathlib import Path
    from .configuration import add_backend_arguments, backend_overrides, load_options
    from .manifest import sha256
    p = argparse.ArgumentParser(description='Occurrence, unique-value and character-protection scoring')
    p.add_argument('--gold',required=True,type=Path)
    p.add_argument('--predictions',type=Path,help='Offline scoring; no model is loaded')
    p.add_argument('--config',type=Path)
    p.add_argument('--pipeline',choices=['harness','model_only'])
    add_backend_arguments(p)
    p.add_argument('--output-dir',required=True,type=Path)
    args = p.parse_args(argv)
    try:
        if (args.output_dir/'metrics.json').exists():
            raise ValueError('Evaluation metrics already exist; use a new output directory')
        gold = _read_rows(args.gold,gold=True)
        for row in gold:
            validate_entities(row['text'],row['entities'],flat=False)
        metadata = dict(gold_sha256=sha256(args.gold),input_fields=['text'],gold_in_model_input=False)
        if args.predictions:
            predictions = _read_rows(args.predictions)
            metadata.update(route='offline_predictions',predictions_sha256=sha256(args.predictions))
        else:
            options = load_options(args.config,
                overrides={**backend_overrides(args), 'pipeline': args.pipeline},
                default_pipeline='model_only')
            predictions = asyncio.run(_predict(gold,options))
            metadata.update(route='fresh_inference',pipeline=options['pipeline'],backend=options['backend'],
                            configured_model=options['model'],device=options['device'])
            if options['backend'] == 'embedded':
                metadata['engine'] = options['engine']
                metadata['cpu_threads'] = options['cpu_threads']
                if options['engine'] == 'llama_cpp':
                    metadata.update(prefix_cache=options['prefix_cache'], warmup=options['warmup'])
            if options['model_package_path']:
                metadata['model_manifest_sha256']=sha256(Path(options['model_package_path'])/'manifest.json')
            if options['pipeline']=='harness':
                from privacy_gateway.config import Settings
                settings=Settings.load(options['config_path'])
                metadata['policy_sha256']=sha256(settings.policy_path)
                if settings.custom_rules_path:
                    metadata['custom_rules_sha256']=sha256(settings.custom_rules_path)
        report = dict(overall=score(gold,predictions),by_source={},protocol=metadata,
            scoring='span=(label,start,end); entity_list_raw=(label,text); entity_list_trim=(label,text.strip()); character union is label agnostic')
        lookup={r['id']:r for r in predictions}
        for source in sorted({r.get('dataset_split','unspecified') for r in gold}):
            group=[r for r in gold if r.get('dataset_split','unspecified')==source]
            report['by_source'][source]=score(group,[lookup[r['id']] for r in group])
        args.output_dir.mkdir(parents=True,exist_ok=True)
        (args.output_dir/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        if not args.predictions:
            (args.output_dir/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions),encoding='utf8')
        print(json.dumps(report['overall'],ensure_ascii=False))
        return 0
    except (ValueError,TypeError,OSError,RuntimeError,ImportError,KeyError) as error:
        import sys
        print(f'Evaluation failed: {type(error).__name__}: {error}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

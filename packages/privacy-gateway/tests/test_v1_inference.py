import asyncio
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading

import httpx
import pytest


def api():
    assert importlib.util.find_spec('privacy_inference.client') is not None, 'Independent inference client is missing'
    return importlib.import_module('privacy_inference.client')


def entity(text, start, end, label='person'):
    return dict(start=start, end=end, label=label, text=text[start:end])


@pytest.mark.asyncio
async def test_api_chunking_unicode_exact_occurrences_and_reversible_rendering():
    m = api()
    text = '甲' * 16 + '张三' + '乙' * 20 + '😀'
    requests = []
    def handler(request):
        body = json.loads(request.content); requests.append(body)
        value = body['text']; start = value.find('张三')
        return httpx.Response(200, json=dict(model='unit', request_id=body['request_id'],
            entities=[] if start < 0 else [entity(value, start, start + 2)]))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        from privacy_inference.api import APIBackend
        async with m.ModelClient(APIBackend('http://unit/v1', 'unit', client=http), max_chunk_chars=20, overlap=5) as client:
            result = await client.redact(text)
    assert result['entities'] == [entity(text, 16, 18)]
    from privacy_inference.rendering import restore
    assert restore(result['redacted_text'], result['replacement_map']) == text
    assert all(set(r) == {'text', 'request_id'} for r in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['model', 'request_id', 'wrong_text', 'overlap', 'bool', 'extra'])
async def test_api_rejects_wrong_identity_or_invalid_spans(kind):
    m = api()
    from privacy_inference.api import APIBackend
    from privacy_inference.protocol import InferenceError
    def handler(request):
        body = json.loads(request.content)
        e = entity('abc', 0, 2)
        result = dict(model='unit', request_id=body['request_id'], entities=[e])
        if kind in ('model', 'request_id'): result[kind] = 'wrong'
        elif kind == 'wrong_text': e['text'] = 'wrong'
        elif kind == 'overlap': result['entities'].append(entity('abc', 1, 3))
        elif kind == 'bool': e['start'] = False
        else: e['confidence'] = 1
        return httpx.Response(200, json=result)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        async with m.ModelClient(APIBackend('http://unit/v1', 'unit', client=http)) as client:
            with pytest.raises(InferenceError): await client.recognize('abc')


def test_rendering_preserves_predictions_and_handles_overlap_and_literal_masks():
    api()
    from privacy_inference.rendering import redact, restore
    text = '<SENSITIVE:1>甲乙丙丁'
    entities = [entity(text, 13, 16), entity(text, 15, 17, 'secret')]
    original = [dict(e) for e in entities]
    result = redact(text, entities)
    assert entities == original and result['entities'] == original
    assert result['redacted_text'].startswith('<SENSITIVE:1>')
    assert '<SENSITIVE:1>' not in result['replacement_map']
    assert restore(result['redacted_text'], result['replacement_map']) == text


def test_pure_model_does_not_add_rules_or_propagate_same_value():
    api()
    from privacy_inference.rendering import redact
    text = '张三和张三 password=synthetic-secret'
    result = redact(text, [entity(text, 0, 2)])
    assert result['redacted_text'].endswith('和张三 password=synthetic-secret')
    assert len(result['replacement_map']) == 1


def test_pure_api_import_has_no_harness_or_tensor_dependencies():
    api()
    code = "import privacy_inference; from privacy_inference.client import ModelClient; from privacy_inference.api import APIBackend; import sys; assert not any(n == 'privacy_gateway' or n.startswith('privacy_gateway.') or n == 'torch' or n.startswith('torch.') for n in sys.modules)"
    subprocess.run([sys.executable, '-c', code], check=True)


@pytest.mark.asyncio
async def test_worker_loads_once_on_owner_thread_and_closes():
    api()
    from privacy_inference.worker import ModelWorker
    events = []
    class Engine:
        def __init__(self): events.append(('load', threading.get_ident()))
        def predict_chunk(self, text):
            events.append(('predict', threading.get_ident())); return []
        def close(self): events.append(('close', threading.get_ident()))
    worker = ModelWorker(Engine, capacity=2)
    await asyncio.to_thread(worker.start)
    for _ in range(3): assert await asyncio.wrap_future(worker.submit('text')) == []
    await asyncio.to_thread(worker.close)
    assert [x[0] for x in events] == ['load', 'predict', 'predict', 'predict', 'close']
    assert len({x[1] for x in events}) == 1
    assert not worker.thread.is_alive()


@pytest.mark.asyncio
async def test_worker_queue_is_bounded_and_closes_pending_work():
    api()
    from privacy_inference.worker import ModelWorker
    from privacy_inference.protocol import InferenceError
    begun, release = threading.Event(), threading.Event()
    class Engine:
        def predict_chunk(self, text): begun.set(); release.wait(5); return []
        def close(self): pass
    worker = ModelWorker(Engine, capacity=1)
    await asyncio.to_thread(worker.start)
    first = worker.submit('one')
    await asyncio.to_thread(begun.wait, 3)
    pending = worker.submit('two')
    try:
        with pytest.raises(InferenceError, match='queue'): worker.submit('three')
    finally:
        release.set()
        await asyncio.to_thread(worker.close)
    assert first.done() and pending.done()


def test_manifest_rejects_tampering_and_path_escape(tmp_path):
    api()
    from hashlib import sha256
    from privacy_inference.manifest import load_manifest
    from privacy_inference.protocol import LABELS

    package = tmp_path / 'model'
    assets = {
        'adapter/adapter_model.safetensors': b'synthetic adapter',
        'adapter/adapter_config.json': b'{}',
        'entity_head.safetensors': b'synthetic head',
        'head_config.json': b'{}',
        'system_prompt.txt': b'synthetic prompt',
    }
    for name, content in assets.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    data = dict(format_version=1, runtime_contract_version=1, model_id='synthetic',
                labels=list(LABELS), threshold=0.0,
                chunking=dict(max_chars=2000, overlap=200),
                files={name: sha256(content).hexdigest() for name, content in assets.items()},
                prompt_normalized_sha256=sha256(assets['system_prompt.txt']).hexdigest())
    manifest = package / 'manifest.json'
    manifest.write_text(json.dumps(data), encoding='utf8')
    assert load_manifest(package) == data

    (package / 'entity_head.safetensors').write_bytes(b'tampered head')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        load_manifest(package)
    (package / 'entity_head.safetensors').write_bytes(assets['entity_head.safetensors'])

    bad = dict(data, files=dict(data['files'], **{'../outside': '0' * 64}))
    manifest.write_text(json.dumps(bad), encoding='utf8')
    with pytest.raises(ValueError, match='escapes its package'):
        load_manifest(package)


def test_scoring_keeps_occurrences_separate_and_whitespace_metric_explicit():
    api()
    from privacy_inference.evaluation import score
    text = '张三 张三'
    gold = [dict(id='x', text=text, entities=[entity(text, 0, 2), entity(text, 3, 5)])]
    pred = [dict(id='x', entities=[entity(text, 0, 2)])]
    result = score(gold, pred)
    assert result['span']['tp'] == 1 and result['span']['fn'] == 1
    assert result['entity_list_trim']['f1'] == 1
    assert result['characters']['missed'] == 2
    assert result['fully_correct_records'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('pipeline',['model_only','harness'])
async def test_failed_document_cancels_its_remaining_window_tasks(pipeline):
    m=api()
    from privacy_inference.protocol import InferenceError
    begun,cancelled=asyncio.Event(),asyncio.Event()
    class Backend:
        model='unit'
        async def predict_chunk(self,text):
            if len(text)==20:
                await begun.wait()
                raise InferenceError('synthetic failure')
            begun.set()
            try:await asyncio.Event().wait()
            finally:cancelled.set()
        async def close(self):pass
    if pipeline=='model_only':
        client=m.ModelClient(Backend(),max_chunk_chars=20,overlap=5)
        call,close,error=client.recognize,client.close,InferenceError
    else:
        from privacy_gateway.detectors.local_llm import LocalLLMDetector
        from privacy_gateway.models import DetectionUnavailable
        client=LocalLLMDetector(base_url=None,model='unit',response_protocol='entity_spans',
            input_protocol='text',span_backend=Backend(),max_chunk_chars=20,chunk_overlap_chars=5)
        call,close,error=client.detect,client.aclose,DetectionUnavailable
    try:
        with pytest.raises(error):await call('甲'*30)
        assert cancelled.is_set(), 'Failed document left an inference window running'
    finally:await close()

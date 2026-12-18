import asyncio
import importlib.util
import json
import subprocess
import sys

import pytest


def require(name):
    assert importlib.util.find_spec(name) is not None, f'{name} is missing'


def test_server_reuses_backend_and_enforces_identity_and_input_contract():
    require('privacy_inference.server')
    from privacy_inference.server import create_app
    from fastapi.testclient import TestClient
    events = []
    class Backend:
        model = 'unit'
        async def start(self): events.append('start')
        async def close(self): events.append('close')
        async def predict_chunk(self, text):
            events.append('predict')
            return [dict(start=0, end=1, label='person', text=text[0])]
    with TestClient(create_app(Backend(), api_key='synthetic-service-key')) as http:
        assert http.get('/healthz').json()['ready'] is True
        assert http.post('/v1/entities', json={'text':'甲'}).status_code == 401
        headers = {'authorization':'Bearer synthetic-service-key'}
        r = http.post('/v1/entities', headers=headers, json={'text':'😀甲','request_id':'x'})
        assert r.json()['model'] == 'unit' and r.json()['request_id'] == 'x'
        assert r.json()['entities'][0]['text'] == '😀'
        assert http.post('/v1/entities', headers=headers, json={'text':'甲','entities':[]}).status_code == 422
        assert http.post('/v1/entities', headers=headers, json={'text':'甲' * 2001}).status_code == 422
    assert events == ['start','predict','close']


@pytest.mark.asyncio
async def test_cli_pure_model_outputs_text_and_restores_without_harness(tmp_path, monkeypatch):
    require('privacy_inference.cli')
    from privacy_inference import cli
    from privacy_inference.client import ModelClient
    class Backend:
        model = 'unit'
        async def predict_chunk(self, text): return [dict(start=0,end=2,label='person',text=text[:2])]
        async def close(self): pass
    monkeypatch.setattr(cli, 'client_from_options', lambda options: ModelClient(Backend()))
    out = tmp_path / 'result.jsonl'
    assert await cli.run(cli.parser(default_pipeline='model_only').parse_args(['redact','--text','张三和张三','--output',str(out)])) == 0
    d = json.loads(out.read_text('utf8'))
    assert d['redacted_text'] == '<SENSITIVE:1>和张三'
    restored = tmp_path / 'restored.jsonl'
    assert await cli.run(cli.parser().parse_args(['restore','--text',d['redacted_text'],'--mapping',str(out),'--output',str(restored)])) == 0
    assert json.loads(restored.read_text('utf8'))['text'] == '张三和张三'


def test_configuration_path_priority_and_pipeline_are_independent(tmp_path, monkeypatch):
    require('privacy_inference.configuration')
    from privacy_inference.configuration import load_options
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('pipeline: model_only\nlocal_llm:\n  backend: embedded\n  base_model_path: ../base\n  model_package_path: pair\n', encoding='utf8')
    monkeypatch.setenv('PRIVACY_GATEWAY_DEVICE','cpu')
    opts = load_options(cfg, overrides={'device':'cuda:0'})
    assert opts['pipeline'] == 'model_only' and opts['backend'] == 'embedded'
    assert opts['base_model_path'] == str((tmp_path / '../base').resolve())
    assert opts['device'] == 'cuda:0'


def test_model_only_honors_existing_limits_and_chunk_environment(monkeypatch):
    from privacy_inference.configuration import load_options
    monkeypatch.setenv('PRIVACY_GATEWAY_MAX_REQUEST_CHARS','12')
    monkeypatch.setenv('PRIVACY_GATEWAY_LOCAL_LLM_MAX_CHUNK_CHARS','1000')
    monkeypatch.setenv('PRIVACY_GATEWAY_LOCAL_LLM_CHUNK_OVERLAP_CHARS','50')
    monkeypatch.setenv('PRIVACY_GATEWAY_LOCAL_LLM_MAX_PARALLEL_CHUNKS','1')
    monkeypatch.setenv('PRIVACY_GATEWAY_LOCAL_LLM_CONTEXT_WINDOW_CHARS','0')
    monkeypatch.setenv('PRIVACY_GATEWAY_LOCAL_LLM_RESPONSE_PROTOCOL','entity_spans')
    monkeypatch.setenv('PRIVACY_GATEWAY_LOCAL_LLM_INPUT_PROTOCOL','text')
    opts=load_options(default_pipeline='model_only')
    assert (opts['max_request_chars'],opts['max_chunk_chars'],opts['chunk_overlap_chars'],opts['max_parallel_chunks'])==(12,1000,50,1)


def test_cli_help_does_not_require_models_or_torch():
    require('privacy_inference.cli')
    code = "import sys; from privacy_inference.cli import parser; parser().format_help(); assert 'torch' not in sys.modules; assert 'privacy_gateway' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],check=True)


def test_offline_evaluation_entry_keeps_failed_cases_in_denominator(tmp_path):
    from privacy_inference import evaluation
    assert hasattr(evaluation, 'main'), 'Evaluation command is missing'
    text='张三'
    gold=tmp_path/'gold.jsonl';pred=tmp_path/'pred.jsonl';out=tmp_path/'report'
    gold.write_text(json.dumps(dict(id='one',text=text,entities=[dict(start=0,end=2,label='person',text=text)])),encoding='utf8')
    pred.write_text(json.dumps(dict(id='one',entities=[],error='execution_failed')),encoding='utf8')
    assert evaluation.main(['--gold',str(gold),'--predictions',str(pred),'--output-dir',str(out)])==0
    metrics=json.loads((out/'metrics.json').read_text('utf8'))
    assert metrics['overall']['records']==1 and metrics['overall']['failed_records']==1
    assert metrics['overall']['span']['fn']==1

import json
from hashlib import sha256
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest

from privacy_inference.cli import main
from privacy_inference.configuration import backend_from_options, load_options


@pytest.fixture
def pair(tmp_path):
    """A valid package envelope; the native engine itself is stubbed below."""
    from privacy_inference.protocol import LABELS

    package = tmp_path / 'synthetic-package'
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
    manifest = dict(format_version=1, runtime_contract_version=1, model_id='synthetic',
                    labels=list(LABELS), threshold=0.0,
                    chunking=dict(max_chars=2000, overlap=200),
                    files={name: sha256(content).hexdigest() for name, content in assets.items()},
                    prompt_normalized_sha256=sha256(assets['system_prompt.txt']).hexdigest())
    (package / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
    return package


@pytest.fixture
def native_stub(monkeypatch):
    events = []
    module = ModuleType('privacy_inference.runtime.native')

    class NativeEntityModel:
        startup_details = dict(backend='cpu', device='cpu', acceleration_probed=False)

        def __init__(self, base_model, *, weights_dir, native_runtime, tokenizer_dir,
                     device, cpu_threads, prefix_cache, progress=None):
            events.append(('load', threading.current_thread(), base_model, weights_dir,
                           native_runtime, tokenizer_dir, device, cpu_threads, prefix_cache))
            if progress is not None:
                progress('verify_assets')
                progress('load_model')

        def warmup(self):
            events.append(('warmup', threading.current_thread()))

        def predict_chunk(self, text):
            events.append(('predict', threading.current_thread()))
            return [dict(start=0, end=2, label='person', text=text[:2])]

        def close(self):
            events.append(('close', threading.current_thread()))

    def validate_native_assets(base_model, *, weights_dir, native_runtime, tokenizer_dir):
        events.append(('verify', Path(base_model), Path(weights_dir), Path(native_runtime),
                       Path(tokenizer_dir)))
        return {'base_gguf_sha256': 'expected-base-sha'}

    module.NativeEntityModel = NativeEntityModel
    module.NativeDeviceError = RuntimeError
    module.validate_native_assets = validate_native_assets
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return events


def test_native_config_paths_and_boolean_overrides(tmp_path, monkeypatch):
    from privacy_gateway.config import Settings

    config = tmp_path / 'config.yaml'
    config.write_text(
        'local_llm:\n  engine: llama_cpp\n  native_runtime: runtime\n'
        '  tokenizer_path: hftokenizer\n  cpu_threads: 6\n  prefix_cache: false\n',
        encoding='utf8',
    )
    monkeypatch.setenv('PRIVACY_GATEWAY_PREFIX_CACHE', 'yes')
    assert load_options(config, overrides={'prefix_cache': False})['prefix_cache'] is False
    options = load_options(config)
    settings = Settings.load(config)
    assert options['engine'] == settings.local_llm_engine == 'llama_cpp'
    assert options['native_runtime'] == str(settings.local_llm_native_runtime) == str(tmp_path / 'runtime')
    assert options['tokenizer_path'] == str(settings.local_llm_tokenizer_path) == str(tmp_path / 'hftokenizer')
    assert options['prefix_cache'] is settings.local_llm_prefix_cache is True
    assert options['cpu_threads'] == settings.local_llm_cpu_threads == 6


@pytest.mark.parametrize('pipeline,placeholder', [('model_only', '<SENSITIVE:1>'), ('harness', '<PERSON:1>')])
def test_native_cli_redaction_consumes_same_spans_across_pipelines(
        pipeline, placeholder, tmp_path, native_stub, pair):
    out = tmp_path / 'out.jsonl'
    base = tmp_path / 'base.gguf'
    runtime = tmp_path / 'runtime'
    tokenizer = tmp_path / 'tokenizer'
    assert main([
        'redact', '--pipeline', pipeline, '--backend', 'embedded', '--engine', 'llama_cpp',
        '--base-model', str(base), '--model-package', str(pair), '--native-runtime', str(runtime),
        '--tokenizer-path', str(tokenizer), '--cpu-threads', '6', '--no-prefix-cache',
        '--device', 'cpu', '--text', '张三正在整理计划。', '--output', str(out),
    ]) == 0
    assert json.loads(out.read_text('utf8'))['redacted_text'] == placeholder + '正在整理计划。'
    assert [event[0] for event in native_stub] == ['load', 'predict', 'close']
    assert native_stub[0][2:] == (base, pair, runtime, tokenizer, 'cpu', 6, False)
    assert len({event[1] for event in native_stub}) == 1


def test_native_serving_warms_in_the_owner_thread(tmp_path, native_stub, capsys, pair):
    from fastapi.testclient import TestClient
    from privacy_inference.server import create_app

    options = load_options(overrides=dict(backend='embedded', engine='llama_cpp',
        base_model_path=tmp_path/'base.gguf', model_package_path=pair, native_runtime=tmp_path/'runtime',
        warmup=True))
    with TestClient(create_app(backend_from_options(options))) as client:
        assert client.get('/healthz').json()['ready']
        assert [event[0] for event in native_stub] == ['load', 'warmup']
        response = client.post('/v1/entities', json={'text': '张三', 'request_id': 'native-test'})
        assert response.json()['entities'] == [dict(start=0, end=2, label='person', text='张三')]
    assert [event[0] for event in native_stub] == ['load', 'warmup', 'predict', 'close']
    assert len({event[1] for event in native_stub}) == 1
    message = next(line for line in capsys.readouterr().err.splitlines() if line.startswith('Native model ready '))
    assert json.loads(message.removeprefix('Native model ready '))['device'] == 'cpu'


def test_api_ignores_engine_specific_paths_and_never_imports_either_engine():
    import subprocess

    code = '''
import asyncio
import sys
from privacy_inference.configuration import backend_from_options, load_options
opts = load_options(overrides={"backend": "api", "engine": "llama_cpp", "base_url": "http://localhost:1/v1"})
asyncio.run(backend_from_options(opts).close())
assert "torch" not in sys.modules
assert "numpy" not in sys.modules
assert "privacy_inference.runtime.native" not in sys.modules
'''
    subprocess.run([sys.executable, '-c', code], check=True)


def test_verify_dispatches_gguf_validation_without_loading_the_worker(tmp_path, native_stub, pair):
    base, runtime, tokenizer, out = (tmp_path / p for p in ('base.gguf', 'runtime', 'tokenizer', 'out.jsonl'))
    assert main([
        'verify', '--engine', 'llama_cpp', '--base-model', str(base), '--model-package', str(pair),
        '--native-runtime', str(runtime), '--tokenizer-path', str(tokenizer), '--output', str(out),
    ]) == 0
    assert json.loads(out.read_text('utf8'))['base'] == {'base_gguf_sha256': 'expected-base-sha'}
    assert native_stub == [('verify', base, pair, runtime, tokenizer)]


def test_fresh_evaluation_records_the_selected_engine(tmp_path, native_stub, pair):
    from privacy_inference.evaluation import main as evaluate

    gold, out = tmp_path/'gold.jsonl', tmp_path/'report'
    gold.write_text(json.dumps(dict(id='one', text='张三',
        entities=[dict(start=0, end=2, text='张三', label='person')])), encoding='utf8')
    assert evaluate([
        '--gold', str(gold), '--output-dir', str(out), '--backend', 'embedded', '--engine', 'llama_cpp',
        '--base-model', str(tmp_path/'base.gguf'), '--model-package', str(pair),
        '--native-runtime', str(tmp_path/'runtime'), '--cpu-threads', '6', '--no-prefix-cache',
    ]) == 0
    result = json.loads((out/'metrics.json').read_text('utf8'))
    assert result['protocol']['engine'] == 'llama_cpp'
    assert result['protocol']['cpu_threads'] == 6
    assert result['protocol']['prefix_cache'] is False
    assert result['overall']['span']['tp'] == 1
    assert [event[0] for event in native_stub] == ['load', 'predict', 'close']


@pytest.mark.parametrize('pipeline', ['model_only', 'harness'])
def test_native_evaluation_startup_error_aborts_scoring(tmp_path, monkeypatch, pipeline, pair):
    from privacy_inference.evaluation import main as evaluate

    threads = []
    module = ModuleType('privacy_inference.runtime.native')

    def missing_runtime(*args, **kwargs):
        threads.append(threading.current_thread())
        raise FileNotFoundError('Missing native runtime asset')

    module.NativeEntityModel = missing_runtime
    module.NativeDeviceError = RuntimeError
    monkeypatch.setitem(sys.modules, module.__name__, module)
    gold, out = tmp_path/'gold.jsonl', tmp_path/'report'
    gold.write_text(json.dumps(dict(id='one', text='张三', entities=[])), encoding='utf8')
    assert evaluate([
        '--gold', str(gold), '--output-dir', str(out), '--pipeline', pipeline,
        '--backend', 'embedded', '--engine', 'llama_cpp', '--base-model', str(tmp_path/'base.gguf'),
        '--model-package', str(pair), '--native-runtime', str(tmp_path/'runtime'),
    ]) == 1
    assert not out.exists()
    assert len(threads) == 1 and not threads[0].is_alive()



@pytest.mark.parametrize("pipeline", ["harness", "model_only"])
def test_web_progress_reaches_the_native_owner_in_both_pipelines(
        pipeline, pair, native_stub, tmp_path, monkeypatch):
    import asyncio
    from io import StringIO

    from privacy_gateway.web_worker import WebWorker, serve_lines

    base, runtime, tokenizer = (tmp_path / name for name in ('base.gguf', 'runtime', 'tokenizer'))
    base.touch()
    runtime.mkdir()
    tokenizer.mkdir()
    for name in ('runtime-manifest.json', 'spark17_backbone.dll', 'spark17_head.dll'):
        (runtime / name).touch()
    for name in ('tokenizer.json', 'chat_template.jinja'):
        (tokenizer / name).touch()
    for name, value in (("BASE_MODEL", base), ("MODEL_PACKAGE", pair),
                        ("RUNTIME", runtime), ("TOKENIZER_PATH", tokenizer), ("DEVICE", "cpu")):
        monkeypatch.setenv(f'SPARKACE_PRIVACY_{name}', str(value))
    monkeypatch.setattr(sys, 'platform', 'win32')

    destination = StringIO()
    records = [json.dumps(dict(requestId=rid, text='张三', format='txt', progress=True))
               for rid in ('initial', 'again')]
    asyncio.run(serve_lines(records, destination, WebWorker(backend='local', pipeline=pipeline)))
    packets = [json.loads(line) for line in destination.getvalue().splitlines()]
    assert [packet.get('stage', packet.get('status')) for packet in packets] == [
        'verify_assets', 'load_model', 'redact', 'ok', 'redact', 'ok',
    ]
    assert [event[0] for event in native_stub] == ['load', 'predict', 'predict', 'close']
    threads = {event[1] for event in native_stub}
    assert len(threads) == 1 and threading.current_thread() not in threads

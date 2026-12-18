"""Lightweight configuration; model-only users do not import Harness settings."""
import argparse
import os
from pathlib import Path
import yaml

DEFAULT_MODEL = 'spark-x2.6-1.7b-joint-head-replay65-850'
ENGINE_NAMES = ('torch', 'llama_cpp')
MODEL_PATH_OPTIONS = ('base_model_path', 'model_package_path', 'native_runtime', 'tokenizer_path')
BACKEND_OPTIONS = ('backend', *MODEL_PATH_OPTIONS, 'base_url', 'model', 'device', 'engine',
                   'cpu_threads', 'prefix_cache', 'warmup')


def add_backend_arguments(parser):
    parser.add_argument('--backend', choices=['api', 'embedded'])
    parser.add_argument('--base-model', dest='base_model_path')
    parser.add_argument('--model-package', dest='model_package_path')
    parser.add_argument('--base-url')
    parser.add_argument('--model')
    parser.add_argument('--device')
    parser.add_argument('--engine', choices=ENGINE_NAMES, help='Local inference engine for embedded mode')
    parser.add_argument('--native-runtime', help='Directory with the native runtime binaries')
    parser.add_argument('--tokenizer-path', help='Directory with the original Spark tokenizer assets')
    parser.add_argument('--cpu-threads', type=int)
    parser.add_argument('--prefix-cache', action=argparse.BooleanOptionalAction, default=None,
                        help='Reuse the fixed system prefix in the native engine')
    parser.add_argument('--warmup', action=argparse.BooleanOptionalAction, default=None,
                        help='Run native warmup in the model worker before it is ready')


def backend_overrides(args):
    return {name: getattr(args, name) for name in BACKEND_OPTIONS}


def _boolean(value, name):
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, int)):
        normalized = str(value).strip().lower()
        if normalized in ('true', 'yes', 'on', '1', 'y', 't'):
            return True
        if normalized in ('false', 'no', 'off', '0', 'n', 'f'):
            return False
    raise ValueError(f'{name} must be a boolean')


def load_options(path=None, *, overrides=None, default_pipeline='harness'):
    path = path or os.environ.get('PRIVACY_GATEWAY_CONFIG_PATH')
    config = Path(path).expanduser().resolve() if path else None
    data = yaml.safe_load(config.read_text('utf-8-sig')) or {} if config else {}
    if (not isinstance(data, dict) or not isinstance(data.get('local_llm', {}), dict)
            or not isinstance(data.get('limits', {}), dict)):
        raise ValueError('Configuration must contain a local_llm mapping')
    local = data.get('local_llm', {})
    options = dict(pipeline=data.get('pipeline', default_pipeline), backend='api',
        model=DEFAULT_MODEL, base_url=None, api_key=None, base_model_path=None,
        model_package_path=None, device='auto', cpu_threads=2, queue_capacity=64,
        engine='torch', native_runtime=None, tokenizer_path=None, prefix_cache=True, warmup=False,
        max_chunk_chars=2000, chunk_overlap_chars=200, max_parallel_chunks=2,
        timeout_seconds=180., max_request_chars=data.get('limits', {}).get('max_request_chars', 200000),
        response_protocol='entity_spans', input_protocol='text', context_window_chars=0)
    for name in options:
        if name in local:
            options[name] = local[name]
    env = dict(backend='PRIVACY_GATEWAY_MODEL_BACKEND', model='PRIVACY_GATEWAY_LOCAL_LLM_MODEL',
        base_url='PRIVACY_GATEWAY_LOCAL_LLM_BASE_URL', api_key='PRIVACY_GATEWAY_LOCAL_LLM_API_KEY',
        base_model_path='PRIVACY_GATEWAY_BASE_MODEL_PATH', model_package_path='PRIVACY_GATEWAY_MODEL_PACKAGE_PATH',
        device='PRIVACY_GATEWAY_DEVICE', pipeline='PRIVACY_GATEWAY_PIPELINE',
        engine='PRIVACY_GATEWAY_ENGINE', native_runtime='PRIVACY_GATEWAY_NATIVE_RUNTIME',
        tokenizer_path='PRIVACY_GATEWAY_TOKENIZER_PATH', prefix_cache='PRIVACY_GATEWAY_PREFIX_CACHE',
        warmup='PRIVACY_GATEWAY_WARMUP', cpu_threads='PRIVACY_GATEWAY_CPU_THREADS',
        max_request_chars='PRIVACY_GATEWAY_MAX_REQUEST_CHARS',
        max_chunk_chars='PRIVACY_GATEWAY_LOCAL_LLM_MAX_CHUNK_CHARS',
        chunk_overlap_chars='PRIVACY_GATEWAY_LOCAL_LLM_CHUNK_OVERLAP_CHARS',
        max_parallel_chunks='PRIVACY_GATEWAY_LOCAL_LLM_MAX_PARALLEL_CHUNKS',
        response_protocol='PRIVACY_GATEWAY_LOCAL_LLM_RESPONSE_PROTOCOL',
        input_protocol='PRIVACY_GATEWAY_LOCAL_LLM_INPUT_PROTOCOL',
        context_window_chars='PRIVACY_GATEWAY_LOCAL_LLM_CONTEXT_WINDOW_CHARS')
    for name, variable in env.items():
        if variable in os.environ:
            options[name] = os.environ[variable]
    for name in MODEL_PATH_OPTIONS:
        if options[name]:
            p = Path(options[name]).expanduser()
            options[name] = str(p.resolve() if p.is_absolute() else ((config.parent if config else Path.cwd()) / p).resolve())
    for name, value in (overrides or {}).items():
        if value is not None:
            options[name] = str(Path(value).expanduser().resolve()) if name in MODEL_PATH_OPTIONS else value
    for name in ('max_request_chars','max_chunk_chars','chunk_overlap_chars',
                 'max_parallel_chunks','context_window_chars','cpu_threads','queue_capacity'):
        if isinstance(options[name], bool):
            raise ValueError(f'{name} must be an integer')
        options[name] = int(options[name])
    for name in ('prefix_cache', 'warmup'):
        options[name] = _boolean(options[name], name)
    for name in ('pipeline','backend','model','device','engine','response_protocol','input_protocol'):
        if not isinstance(options[name], str):
            raise ValueError(f'{name} must be a string')
        options[name] = options[name].strip()
    for name in ('base_url','api_key'):
        if isinstance(options[name], str):
            options[name] = options[name].strip() or None
    if options['pipeline'] not in ('harness', 'model_only') or options['backend'] not in ('api', 'embedded'):
        raise ValueError('pipeline must be harness/model_only; backend must be api/embedded')
    if options['engine'] not in ENGINE_NAMES:
        raise ValueError('engine must be torch or llama_cpp')
    default_package = Path(__file__).resolve().parents[2] / 'models/spark-x26-17b-replay65-850'
    if not options['model_package_path'] and default_package.is_dir():
        options['model_package_path'] = str(default_package)
    options['config_path'] = str(config) if config else None
    return options


def backend_from_options(options, *, progress=None):
    if options['response_protocol'] != 'entity_spans' or options['input_protocol'] != 'text' or options['context_window_chars']:
        raise ValueError('Independent inference requires entity_spans + text without contextual metadata')
    if options['backend'] == 'api':
        from .api import APIBackend
        return APIBackend(options['base_url'], options['model'], api_key=options['api_key'],
                          timeout_seconds=options['timeout_seconds'])
    from .embedded import EmbeddedBackend
    return EmbeddedBackend(options['base_model_path'], options['model_package_path'],
        device=options['device'], cpu_threads=options['cpu_threads'], queue_capacity=options['queue_capacity'],
        engine=options['engine'], native_runtime=options['native_runtime'],
        tokenizer_path=options['tokenizer_path'], prefix_cache=options['prefix_cache'],
        warmup=options['warmup'], progress=progress)


def client_from_options(options, *, span_backend=None, progress=None):
    from .client import ModelClient
    backend = backend_from_options(options, progress=progress) if span_backend is None else span_backend
    return ModelClient(backend, max_chunk_chars=options['max_chunk_chars'],
        overlap=options['chunk_overlap_chars'], max_parallel_chunks=options['max_parallel_chunks'],
        timeout_seconds=options['timeout_seconds'], max_request_chars=options['max_request_chars'])

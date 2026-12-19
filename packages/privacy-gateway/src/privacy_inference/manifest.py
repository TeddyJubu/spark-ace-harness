"""Model package and external-base checks without importing tensor libraries."""
import hashlib
import json
import math
from pathlib import Path

from .protocol import LABELS


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def child(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Manifest paths must be relative file names')
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('Manifest path escapes its package')
    return path


def load_manifest(package, *, verify_files=True):
    package = Path(package).expanduser().resolve()
    value = json.loads((package / 'manifest.json').read_text('utf-8-sig'))
    if value.get('format_version') != 1 or value.get('runtime_contract_version') != 1:
        raise ValueError('Unsupported model package / runtime contract version')
    if not isinstance(value.get('model_id'), str) or not value['model_id'].strip():
        raise ValueError('Model identifier is missing')
    if tuple(value.get('labels', ())) != LABELS:
        raise ValueError('The ordered ten model labels must match the inference contract')
    threshold = value.get('threshold')
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError('Model threshold must be finite')
    if value.get('chunking') != {'max_chars': 2000, 'overlap': 200}:
        raise ValueError('Unsupported model chunking contract')
    files = value.get('files')
    required = {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json',
                'entity_head.safetensors', 'head_config.json', 'system_prompt.txt'}
    if not isinstance(files, dict) or not required.issubset(files):
        raise ValueError('The paired LoRA/head/Prompt files must be registered')
    for name, digest in files.items():
        path = child(package, name)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError('Invalid model file SHA256')
        if verify_files and (not path.is_file() or sha256(path) != digest):
            raise ValueError(f'Model package file missing or SHA256 mismatch: {name}')
    prompt = child(package, 'system_prompt.txt').read_text('utf-8-sig').strip()
    if hashlib.sha256(prompt.encode()).hexdigest() != value.get('prompt_normalized_sha256'):
        raise ValueError('Model Prompt SHA256 mismatch')
    return value


def validate_base(base, manifest, *, full_weights=False):
    base = Path(base).expanduser().resolve()
    assets = manifest.get('base', {}).get('assets_sha256', {})
    if not assets:
        raise ValueError('External base asset manifest is missing')
    for name, digest in assets.items():
        path = child(base, name)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'External base definition/tokenizer mismatch: {name}')
    config = json.loads((base / 'config.json').read_text('utf-8-sig'))
    if (config.get('model_type'), config.get('hidden_size'), config.get('num_hidden_layers')) != ('spark2_5', 2048, 28):
        raise ValueError('Expected the original 28-layer Spark-X2.6-1.7B backbone')
    shards = manifest.get('base', {}).get('weight_shards_sha256', {})
    if not shards:
        raise ValueError('External base weight shard manifest is missing')
    for name, digest in shards.items():
        path = child(base, name)
        if not path.is_file() or (full_weights and sha256(path) != digest):
            raise ValueError(f'External base weight shard missing or mismatched: {name}')
    return dict(assets_verified=True, full_weight_sha256_verified=full_weights)

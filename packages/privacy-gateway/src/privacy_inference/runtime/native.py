"""Spark llama.cpp backbone and native FP32 span head in one process."""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

from ..manifest import load_manifest, sha256
from ..protocol import LABELS, validate_entities
from .chunks import DEFAULT_MAX_CHARS, iter_chunks
from .coordinates import MAX_PREFIX_TOKENS, character_record, merge_entities

_TEMPLATE_SHA256 = '480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929'
_BASE_GGUF_VARIANTS = frozenset({'BF16', 'Q8_0', 'Q4_K_M'})
_WIDTH = 2048
_BATCH = 128
_P = C.c_void_p
_I = C.c_int
_HEAD_SHAPES = {
    'encoder.gru.bias_hh_l0': (384,),
    'encoder.gru.bias_hh_l0_reverse': (384,),
    'encoder.gru.bias_ih_l0': (384,),
    'encoder.gru.bias_ih_l0_reverse': (384,),
    'encoder.gru.weight_hh_l0': (384, 128),
    'encoder.gru.weight_hh_l0_reverse': (384, 128),
    'encoder.gru.weight_ih_l0': (384, 256),
    'encoder.gru.weight_ih_l0_reverse': (384, 256),
    'encoder.project.0.bias': (256,),
    'encoder.project.0.weight': (256, 2052),
    'pointer.qk.bias': (128,),
    'pointer.qk.weight': (128, 256),
    'pointer.type_bias.bias': (20,),
    'pointer.type_bias.weight': (20, 128),
}


class NativeDeviceError(RuntimeError):
    """A native backend could not run the verified model on the selected device."""


def _library_paths(runtime):
    if sys.platform == 'win32':
        return runtime / 'spark17_backbone.dll', runtime / 'spark17_head.dll'
    if sys.platform == 'darwin':
        return runtime / 'libspark17_backbone.dylib', runtime / 'libspark17_head.dylib'
    raise ValueError('Spark native inference is supported on Windows and macOS')


def _accelerator_backend(device):
    if sys.platform == 'win32' and re.fullmatch(r'Vulkan[0-9]+', device):
        return 'vulkan'
    if sys.platform == 'darwin' and re.fullmatch(r'(?:MTL|Metal)[0-9]*', device, re.IGNORECASE):
        return 'metal'
    return None


def _path(path):
    return Path(path).expanduser().resolve()


def _json(path):
    data = json.loads(path.read_text('utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError(f'Expected JSON object in {path.name}')
    return data


def _check_hash(path, expected):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not isinstance(expected, str) or len(expected) != 64 or sha256(path) != expected:
        raise ValueError(f'Missing or mismatched SHA256 for {path.name}')


def _verify_base_gguf(path, runtime_manifest):
    if 'base_gguf_variants' not in runtime_manifest:
        expected = runtime_manifest.get('base_gguf_sha256')
        _check_hash(path, expected)
        return {'base_gguf_sha256': expected}

    variants = runtime_manifest['base_gguf_variants']
    if not isinstance(variants, dict) or not variants or variants.keys() - _BASE_GGUF_VARIANTS:
        raise ValueError('Invalid base_gguf_variants allowlist')
    by_hash = {}
    for variant, digests in variants.items():
        if isinstance(digests, str):
            digests = [digests]
        if not isinstance(digests, list) or not digests:
            raise ValueError(f'Invalid SHA256 list for base_gguf_variants entry {variant}')
        for digest in digests:
            if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', digest):
                raise ValueError(f'Invalid SHA256 for base_gguf_variants entry {variant}')
            normalized = digest.lower()
            if normalized in by_hash:
                raise ValueError('Duplicate SHA256 in base_gguf_variants allowlist')
            by_hash[normalized] = variant
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    variant = by_hash.get(actual)
    if variant is None:
        raise ValueError(f'SHA256 for {path.name} is outside the base_gguf_variants allowlist')
    return {'base_gguf_sha256': actual, 'base_gguf_variant': variant}


def validate_native_assets(base_model, *, weights_dir, native_runtime, tokenizer_dir=None):
    """Verify the external GGUF, shared libraries and converted adapter without loading them."""
    base, weights, runtime = map(_path, (base_model, weights_dir, native_runtime))
    if tokenizer_dir:
        tokenizer_dir = _path(tokenizer_dir)
    else:
        packaged = weights / 'tokenizer'
        if (packaged / 'tokenizer.json').is_file() and (packaged / 'chat_template.jinja').is_file():
            tokenizer_dir = packaged
        else:
            tokenizer_dir = base.parent / 'Spark-X2.6-1.7B'
    if base.suffix.lower() != '.gguf':
        raise ValueError('Native base model must point to a GGUF file')
    manifest = load_manifest(weights)
    runtime_manifest = _json(runtime / 'runtime-manifest.json')
    adapter_manifest = _json(weights / 'adapter/native-manifest.json')
    source_hash = manifest['files']['adapter/adapter_model.safetensors']
    adapter_config_hash = manifest['files']['adapter/adapter_config.json']
    if adapter_manifest.get('adapter_source_sha256') != source_hash:
        raise ValueError('Converted GGUF adapter is not bound to the paired model package')
    if adapter_manifest.get('adapter_config_sha256') != adapter_config_hash:
        raise ValueError('Converted GGUF adapter is not bound to the paired adapter configuration')
    config = _json(weights / 'head_config.json')
    fixed = dict(method='bigru_global_pointer', input_dim=2052, projection_dim=256,
                 gru_hidden_dim=128, inner_dim=64, max_span_length=315)
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError('Head dimensions differ from the native runtime contract')
    tokenizer_hashes = manifest['base']['assets_sha256']
    if tokenizer_hashes.get('chat_template.jinja') != _TEMPLATE_SHA256:
        raise ValueError('The native backend requires the supported Spark 1.7B chat template')
    backbone_library, head_library = _library_paths(runtime)
    library_suffix = backbone_library.suffix[1:]
    checks = {
        f'backbone_{library_suffix}_sha256': (backbone_library, runtime_manifest.get(
            'backbone_library_sha256', runtime_manifest.get(f'backbone_{library_suffix}_sha256'))),
        f'head_{library_suffix}_sha256': (head_library, runtime_manifest.get(
            'head_library_sha256', runtime_manifest.get(f'head_{library_suffix}_sha256'))),
        'adapter_gguf_sha256': (weights / 'adapter/adapter_model.f32.gguf', adapter_manifest.get('adapter_gguf_sha256')),
        'tokenizer_sha256': (tokenizer_dir / 'tokenizer.json', tokenizer_hashes.get('tokenizer.json')),
        'chat_template_sha256': (tokenizer_dir / 'chat_template.jinja', _TEMPLATE_SHA256),
    }
    # Validate the small executable files and tokenizer before reading gigabytes of GGUF.
    for path, digest in reversed(tuple(checks.values())):
        _check_hash(path, digest)
    base_assets = _verify_base_gguf(base, runtime_manifest)
    return dict(model_id=manifest['model_id'], tokenizer_dir=str(tokenizer_dir),
                adapter_source_sha256=source_hash, adapter_config_sha256=adapter_config_hash,
                **base_assets, **{name: digest for name, (_, digest) in checks.items()})


class NativePrompt:
    """The checked template's two-message path, with thinking and tools disabled."""

    def __init__(self, tokenizer_file, prompt):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.prefix = ('<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.\n\n'
                       + prompt + '<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>')
        self.suffix = '<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|></think>'
        self.fixed_ids = self.tokenizer.encode(self.prefix, add_special_tokens=False).ids

    def prepare(self, text):
        rendered = self.prefix + text + self.suffix
        encoding = self.tokenizer.encode(rendered, add_special_tokens=False)
        begin = len(self.prefix)
        record = character_record(encoding.ids, encoding.offsets, begin, len(text))
        # A token crossing into the body, or another tokenization at that junction,
        # must not enter the retained prefix. Match the independent fixed text's IDs.
        stable = min(record['token_index'], default=0)
        stable = min(stable, len(self.fixed_ids))
        while stable and encoding.ids[:stable] != self.fixed_ids[:stable]:
            stable -= 1
        return rendered, record, stable // _BATCH * _BATCH


def _dll(path, signatures):
    # Add the directory for Windows builds with a dynamically linked GGML backend.
    search = os.add_dll_directory(str(path.parent)) if hasattr(os, 'add_dll_directory') else None
    try:
        dll = C.CDLL(str(path))
    finally:
        if search is not None:
            search.close()
    for name, (arguments, result) in signatures.items():
        function = getattr(dll, name)
        function.argtypes, function.restype = arguments, result
    return dll


class NativeBackbone:
    @staticmethod
    def load_library(library):
        dll = _dll(library, {
            'jev_runtime_abi': ([], _I),
            'jev_model': ([C.c_char_p], _P), 'jev_model_free': ([_P], None),
            'jev_adapter': ([_P, C.c_char_p], _P), 'jev_adapter_free': ([_P], None),
            'jev_context': ([_P, _I, _I, _I, _P], _P), 'jev_context_free': ([_P], None),
            'jev_tokenize': ([_P, C.c_char_p, _I, _I, _P, _I], _I),
            'jev_evaluate_cached': ([_P, _P, _I, _P, _I, _I], _I),
            'jev_projections': ([_P], _I), 'jev_cached_tokens': ([_P], _I),
        })
        if dll.jev_runtime_abi() != 2:
            raise ValueError('Unsupported Spark native bridge ABI')
        return dll

    @staticmethod
    def devices(library):
        enumerate_devices = getattr(library, 'jev_devices_json', None)
        if enumerate_devices is None:
            return []
        enumerate_devices.argtypes = []
        enumerate_devices.restype = C.c_char_p
        try:
            entries = json.loads(enumerate_devices() or b'[]')
        except (ValueError, TypeError) as exc:
            raise ValueError('Invalid native device enumeration') from exc
        if not isinstance(entries, list):
            raise ValueError('Invalid native device enumeration')
        candidates = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get('name'), str):
                raise ValueError('Invalid native device enumeration')
            name = entry['name']
            backend = _accelerator_backend(name)
            if backend and entry.get('type') in ('gpu', 'igpu', 'accelerator'):
                candidates.append((name, backend))
        return candidates

    def __init__(self, library, base, adapter, threads, *, device='cpu', gpu_layers=0):
        self.model = self.adapter = self.context = None
        self.dll = self.load_library(library) if isinstance(library, Path) else library
        self.device = device
        self.gpu_layers = gpu_layers
        try:
            if device == 'cpu':
                self.model = self.dll.jev_model(str(base).encode('utf8'))
            else:
                load_device = getattr(self.dll, 'jev_model_on_device', None)
                if load_device is None:
                    raise NativeDeviceError('accelerator_not_supported_by_runtime')
                load_device.argtypes, load_device.restype = [C.c_char_p, C.c_char_p, _I], _P
                self.model = load_device(str(base).encode('utf8'), device.encode('ascii'), gpu_layers)
            if not self.model:
                raise NativeDeviceError('model_load_failed')
            self.adapter = self.dll.jev_adapter(self.model, str(adapter).encode('utf8'))
            if not self.adapter:
                raise NativeDeviceError('adapter_attach_failed')
            self.context = self.dll.jev_context(self.model, 1, threads, MAX_PREFIX_TOKENS, self.adapter)
            if not self.context:
                raise NativeDeviceError('feature_context_initialization_failed')
        except BaseException:
            self.close()
            raise

    def tokenize(self, rendered):
        import numpy as np

        source = rendered.encode('utf8')
        output = np.empty(len(source) + 16, dtype=np.int32)
        n = self.dll.jev_tokenize(self.model, source, len(source), 1, output.ctypes.data, output.size)
        if n < 0:
            raise RuntimeError('GGUF tokenizer failed')
        return output[:n].tolist()

    def placement(self):
        query_placement = getattr(self.dll, 'jev_model_placement_json', None)
        if query_placement is None:
            return None
        query_placement.argtypes = [_P]
        query_placement.restype = C.c_char_p
        try:
            result = json.loads(query_placement(self.model) or b'null')
        except (ValueError, TypeError) as exc:
            raise ValueError('Invalid native model placement report') from exc
        if (not isinstance(result, dict) or not isinstance(result.get('device'), str)
                or type(result.get('gpu_layers')) is not int or type(result.get('total_layers')) is not int
                or not 0 <= result['gpu_layers'] <= result['total_layers']):
            raise ValueError('Invalid native model placement report')
        return result

    def features(self, ids, keep):
        import numpy as np

        ids = np.asarray(ids, dtype=np.int32, order='C')
        output = np.empty((ids.size, _WIDTH), dtype=np.float32)
        count = self.dll.jev_evaluate_cached(self.context, ids.ctypes.data, ids.size,
                                             output.ctypes.data, output.size, keep)
        if count != output.size or not np.isfinite(output).all():
            raise NativeDeviceError('backbone_inference_failed')
        if self.dll.jev_projections(self.context):
            raise RuntimeError('Native backbone must skip LM vocabulary projection')
        return output, self.dll.jev_cached_tokens(self.context)

    def close(self):
        for name in ('context', 'adapter', 'model'):
            handle = getattr(self, name, None)
            if handle:
                getattr(self.dll, f'jev_{name}_free')(handle)
                setattr(self, name, None)


class Span(C.Structure):
    _fields_ = [('start', _I), ('end', _I), ('label', _I), ('score', C.c_float)]


def _read_fp32_tensors(path, names=None):
    import numpy as np
    from safetensors import safe_open

    with safe_open(path, framework='np') as file:
        tensors = {name: file.get_tensor(name) for name in (file.keys() if names is None else names)}
    if any(array.dtype != np.float32 for array in tensors.values()):
        raise ValueError('The native head inputs must be FP32')
    return tensors


class NativeHead:
    labels = LABELS

    def __init__(self, library, weight_file, threshold):
        import numpy as np

        tensors = _read_fp32_tensors(weight_file)
        if {name: value.shape for name, value in tensors.items()} != _HEAD_SHAPES:
            raise ValueError('Unexpected native head tensor names or shapes')
        # The native ABI accepts one buffer in the order declared above.
        weights = np.concatenate([tensors[name].ravel() for name in _HEAD_SHAPES])
        if not np.isfinite(weights).all():
            raise ValueError('The native head weights must be finite')
        self.dll = _dll(library, {
            'sh_error': ([], C.c_char_p), 'sh_create': ([_P, _I], _P), 'sh_free': ([_P], None),
            'sh_pool': ([_P, _I, _P, _P, _P, _I, _I, _P], _I),
            'sh_forward': ([_P, _P, _I], _I),
            'sh_stage': ([_P, _I, _P, _I], _I),
            'sh_predict': ([_P, C.c_float, _P, _I], _I),
        })
        self.threshold = threshold
        self.handle = self.dll.sh_create(weights.ctypes.data, weights.size)
        if not self.handle:
            self.check(-1)

    def check(self, status):
        if status < 0:
            info = self.dll.sh_error() or b'unknown native head error'
            raise RuntimeError(info.decode('utf8', errors='replace'))
        return status

    def pool(self, hidden, record):
        import numpy as np

        tokens = np.array(record['token_index'], dtype=np.int32)
        characters = np.array(record['char_index'], dtype=np.int32)
        relative = np.array(record['relative'], dtype=np.float32)
        out = np.empty((record['n'], _WIDTH + 4), dtype=np.float32)
        self.check(self.dll.sh_pool(hidden.ctypes.data, len(hidden), tokens.ctypes.data,
                                    characters.ctypes.data, relative.ctypes.data, tokens.size,
                                    len(out), out.ctypes.data))
        return out

    def _forward(self, features):
        import numpy as np

        if not self.handle:
            raise RuntimeError('Native head is closed')
        features = np.asarray(features, dtype=np.float32, order='C')
        if features.ndim != 2 or features.shape[1] != _WIDTH + 4:
            raise ValueError('Expected native character features with shape N×2052')
        self.check(self.dll.sh_forward(self.handle, features.ctypes.data, len(features)))
        return len(features)

    def predict(self, features):
        n = self._forward(features)
        buffer = (Span * max(n, 1))()
        count = self.check(self.dll.sh_predict(self.handle, self.threshold, buffer, n))
        return buffer[:count]

    def scores(self, features):
        """Materialize logits for numerical fixtures and inspection."""
        import numpy as np

        n = self._forward(features)
        output = np.empty((len(LABELS), n, n), dtype=np.float32)
        self.check(self.dll.sh_stage(self.handle, 8, output.ctypes.data, output.size))
        return output

    def close(self):
        if self.handle:
            self.dll.sh_free(self.handle)
            self.handle = None


class NativeEntityModel:
    """Direct spans with the current package's Prompt, thresholds and Unicode positions."""

    def __init__(self, base_model, *, weights_dir, native_runtime, tokenizer_dir=None,
                 device='auto', cpu_threads=6, prefix_cache=True, verify_features=False,
                 gpu_layers=None, progress=None):
        started = time.perf_counter()
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError('CPU threads must be a positive integer')
        if not isinstance(device, str) or (device not in ('auto', 'cpu') and not _accelerator_backend(device)):
            raise ValueError('Use auto, cpu, or a platform-compatible Metal or Vulkan device name')
        if gpu_layers is None:
            gpu_layers = 0 if device == 'cpu' else 28
        if type(gpu_layers) is not int or not 0 <= gpu_layers <= 29 or (device == 'cpu' and gpu_layers):
            raise ValueError('Native GPU-layer count must be 0 through 29 for the requested device')
        if device not in ('auto', 'cpu') and gpu_layers == 0:
            raise ValueError('Explicit accelerators require at least one GPU layer')
        self.prefix_cache, self.verify_features = prefix_cache, verify_features
        self.base_dtype = 'gguf'
        self.last_timings = {}
        self._lock = threading.RLock()
        self.backbone = self.head = None
        base, weights, runtime = map(_path, (base_model, weights_dir, native_runtime))
        if progress is not None:
            progress('verify_assets')
        self.assets = validate_native_assets(base, weights_dir=weights, native_runtime=runtime,
                                             tokenizer_dir=tokenizer_dir)
        if progress is not None:
            progress('load_model')
        self.threshold = load_manifest(weights, verify_files=False)['threshold']
        self.protocol = NativePrompt(Path(self.assets['tokenizer_dir']) / 'tokenizer.json',
                                     (weights / 'system_prompt.txt').read_text('utf-8-sig').strip())
        backbone_library, head_library = _library_paths(runtime)
        try:
            self.head = NativeHead(head_library, weights / 'entity_head.safetensors', self.threshold)
            dll = NativeBackbone.load_library(backbone_library)
            self._select_backbone(dll, base, weights / 'adapter/adapter_model.f32.gguf',
                                  cpu_threads, device, gpu_layers, progress)
        except BaseException:
            self.close()
            raise
        self.load_seconds = time.perf_counter() - started

    def _select_backbone(self, library, base, adapter, threads, requested_device, layers, progress):
        if requested_device == 'auto':
            candidates = NativeBackbone.devices(library) if layers else []
        elif requested_device == 'cpu':
            candidates = []
        else:
            candidates = [(requested_device, _accelerator_backend(requested_device))]
        fallback_reason = 'no_compatible_accelerator' if requested_device == 'auto' and layers else None
        failures = []
        actual_layers = 0
        placement_verified = True
        for device, backend in candidates:
            warming_up = False
            try:
                self.backbone = NativeBackbone(library, base, adapter, threads, device=device,
                                               gpu_layers=layers)
                placement = self.backbone.placement()
                if placement is not None and (not placement['gpu_layers'] or placement['device'] != device):
                    raise NativeDeviceError('accelerator_offload_unavailable')
                if progress is not None:
                    progress('warmup')
                warming_up = True
                self.warmup()
            except NativeDeviceError as exc:
                if self.backbone is not None:
                    self.backbone.close()
                    self.backbone = None
                if requested_device != 'auto':
                    raise
                fallback_reason = str(exc)
                failures.append(dict(device=device, reason=fallback_reason))
                if warming_up and progress is not None:
                    progress('load_model')
            else:
                self.device = device
                placement_verified = placement is not None
                actual_layers = placement['gpu_layers'] if placement_verified else None
                break
        else:
            self.device, backend = 'cpu', 'cpu'
            self.backbone = NativeBackbone(library, base, adapter, threads, device='cpu', gpu_layers=0)
        self.startup_details = dict(
            requested_device=requested_device, device=self.device, backend=backend,
            requested_gpu_layers=layers, gpu_layers=actual_layers, placement_verified=placement_verified,
            acceleration_probed=bool(candidates), fallback_reason=fallback_reason if backend == 'cpu' else None,
            accelerator_failures=failures,
        )
        if 'base_gguf_variant' in self.assets:
            self.startup_details['base_gguf_variant'] = self.assets['base_gguf_variant']

    def predict_chunk(self, text):
        if not isinstance(text, str):
            raise TypeError('text must be a string')
        if not text:
            return []
        if len(text) > DEFAULT_MAX_CHARS:
            raise ValueError('predict_chunk accepts at most 2000 characters; use predict for longer documents')
        with self._lock:
            if self.backbone is None:
                raise RuntimeError('Native model is closed')
            started = time.perf_counter()
            rendered, record, keep = self.protocol.prepare(text)
            ids = record['input_ids']
            if self.backbone.tokenize(rendered) != ids:
                raise ValueError('GGUF tokenizer IDs differ from the released Spark tokenizer')
            tokenized = time.perf_counter()
            keep = keep if self.prefix_cache else 0
            hidden, cached = self.backbone.features(ids, keep)
            evaluated = time.perf_counter()
            features = self.head.pool(hidden, record)
            pooled = time.perf_counter()
            spans = self.head.predict(features)
            result = [dict(start=s.start, end=s.end, label=LABELS[s.label], text=text[s.start:s.end])
                      for s in spans]
            result = validate_entities(text, result)
            finished = time.perf_counter()
            self.last_timings = dict(input_tokens=len(ids), cache_prefix_tokens=keep, cached_tokens=cached,
                                     tokenize_seconds=tokenized - started, backbone_seconds=evaluated - tokenized,
                                     pool_seconds=pooled - evaluated, head_seconds=finished - pooled,
                                     total_seconds=finished - started)
            if self.verify_features:
                self.last_timings['feature_sha256'] = hashlib.sha256(features.tobytes()).hexdigest()
                encoded = json.dumps(ids, separators=(',', ':')).encode()
                self.last_timings['token_ids_sha256'] = hashlib.sha256(encoded).hexdigest()
            return result

    def warmup(self):
        self.predict_chunk('预热。')
        return dict(self.last_timings)

    def predict(self, text, *, record_id=None):
        if not isinstance(text, str):
            raise TypeError('text must be a string')
        if record_id is not None and not isinstance(record_id, str):
            raise TypeError('record_id must be a string or None')
        started = time.perf_counter()
        chunks = iter_chunks(text) if text else []
        outputs = [(offset, self.predict_chunk(chunk)) for offset, chunk in chunks]
        return dict(id=record_id, status='ok', entities=merge_entities(text, outputs),
                    input_characters=len(text), chunks=len(chunks), threshold=self.threshold,
                    device=self.device, base_dtype=self.base_dtype, engine='llama_cpp',
                    elapsed_seconds=time.perf_counter() - started,
                    offset_unit='Unicode code points; start inclusive, end exclusive')

    def close(self):
        with self._lock:
            for name in ('backbone', 'head'):
                component = getattr(self, name, None)
                if component is not None:
                    component.close()
                    setattr(self, name, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

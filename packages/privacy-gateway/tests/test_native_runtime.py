"""Checks for Torch-free import and the current native head's frozen numerics."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def paired_model():
    package = os.environ.get('SPARKACE_PRIVACY_MODEL_PACKAGE')
    if not package:
        pytest.skip('set SPARKACE_PRIVACY_MODEL_PACKAGE to the external released model package')
    return Path(package).expanduser().resolve()


def test_native_api_can_import_without_torch():
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([
        sys.executable, '-B', '-c',
        'import sys; from privacy_inference.runtime.native import NativeEntityModel; '
        'assert "torch" not in sys.modules',
    ], env=env, check=True, capture_output=True, text=True)


def test_character_mapping_anchors_to_literal_body():
    from privacy_inference.runtime.coordinates import character_record

    record = character_record([1, 2, 3, 4, 5], [(0, 2), (2, 3), (2, 3), (3, 5), (5, 7)], 2, 3)
    assert record['token_index'] == [1, 2, 3, 3]
    assert record['char_index'] == [0, 0, 1, 2]
    assert record['hits'] == [2, 1, 1]


def test_supported_chat_template_matches_current_model(paired_model):
    from privacy_inference.runtime.native import _TEMPLATE_SHA256

    manifest = json.loads((paired_model / 'manifest.json').read_text('utf8'))
    assert _TEMPLATE_SHA256 == manifest['base']['assets_sha256']['chat_template.jinja']


def test_stale_adapter_conversion_fails_when_scale_config_changes(tmp_path, monkeypatch):
    from privacy_inference.runtime import native

    runtime, pair = tmp_path / 'runtime', tmp_path / 'pair'
    runtime.mkdir()
    (pair / 'adapter').mkdir(parents=True)
    (runtime / 'runtime-manifest.json').write_text('{}', encoding='utf8')
    (pair / 'adapter/native-manifest.json').write_text(
        json.dumps(dict(adapter_source_sha256='a' * 64, adapter_config_sha256='b' * 64)),
        encoding='utf8',
    )
    monkeypatch.setattr(native, 'load_manifest', lambda *args: dict(files={
        'adapter/adapter_model.safetensors': 'a' * 64,
        'adapter/adapter_config.json': 'c' * 64,
    }))
    with pytest.raises(ValueError, match='paired adapter configuration'):
        native.validate_native_assets(tmp_path / 'base.gguf', weights_dir=pair, native_runtime=runtime)


@pytest.fixture
def native_assets(tmp_path, monkeypatch):
    from privacy_inference.runtime import native

    base = tmp_path / 'Spark-X2.6-1.7B-Q4_K_M.gguf'
    pair, runtime, tokenizer = (tmp_path / name for name in ('pair', 'runtime', 'tokenizer'))
    for directory in (pair / 'adapter', runtime, tokenizer):
        directory.mkdir(parents=True)
    backbone, head = runtime / 'spark17_backbone.dll', runtime / 'spark17_head.dll'

    def write_asset(path, content):
        path.write_bytes(content)
        return native.sha256(path)

    checksum = write_asset(base, b'test base')
    template_hash = write_asset(tokenizer / 'chat_template.jinja', b'test template')
    tokenizer_hash = write_asset(tokenizer / 'tokenizer.json', b'test tokenizer')
    adapter_manifest = dict(
        adapter_source_sha256='a' * 64, adapter_config_sha256='c' * 64,
        adapter_gguf_sha256=write_asset(pair / 'adapter/adapter_model.f32.gguf', b'test adapter'),
    )
    (pair / 'adapter/native-manifest.json').write_text(json.dumps(adapter_manifest), encoding='utf8')
    head_config = dict(method='bigru_global_pointer', input_dim=2052, projection_dim=256,
                       gru_hidden_dim=128, inner_dim=64, max_span_length=315)
    (pair / 'head_config.json').write_text(json.dumps(head_config), encoding='utf8')
    monkeypatch.setattr(native, 'load_manifest', lambda *args: dict(
        model_id='test-pair',
        files={'adapter/adapter_model.safetensors': 'a' * 64, 'adapter/adapter_config.json': 'c' * 64},
        base=dict(assets_sha256={'tokenizer.json': tokenizer_hash, 'chat_template.jinja': template_hash}),
    ))
    monkeypatch.setattr(native, '_library_paths', lambda _: (backbone, head))
    monkeypatch.setattr(native, '_TEMPLATE_SHA256', template_hash)
    runtime_manifest = dict(base_gguf_sha256=checksum,
                            backbone_dll_sha256=write_asset(backbone, b'test backbone'),
                            head_dll_sha256=write_asset(head, b'test head'))
    hashed_assets, sha256 = [], native.sha256

    def record_sha256(path):
        hashed_assets.append(path)
        return sha256(path)

    monkeypatch.setattr(native, 'sha256', record_sha256)

    def validate(*, tokenizer_dir=tokenizer, **overrides):
        (runtime / 'runtime-manifest.json').write_text(
            json.dumps(dict(runtime_manifest, **overrides)), encoding='utf8',
        )
        return native.validate_native_assets(base, weights_dir=pair, native_runtime=runtime,
                                             tokenizer_dir=tokenizer_dir)

    return validate, base, checksum, hashed_assets


def test_native_prefers_complete_packaged_tokenizer_and_keeps_existing_overrides(native_assets):
    validate, base, _, _ = native_assets
    explicit = base.parent / 'tokenizer'
    sibling = base.parent / 'Spark-X2.6-1.7B'
    bundled = base.parent / 'pair/tokenizer'
    sibling.mkdir()
    bundled.mkdir()
    for name in ('tokenizer.json', 'chat_template.jinja'):
        (sibling / name).write_bytes((explicit / name).read_bytes())
    (bundled / 'tokenizer.json').write_bytes((explicit / 'tokenizer.json').read_bytes())
    assert validate(tokenizer_dir=None)['tokenizer_dir'] == str(sibling)
    (bundled / 'chat_template.jinja').write_bytes((explicit / 'chat_template.jinja').read_bytes())
    assert validate(tokenizer_dir=None)['tokenizer_dir'] == str(bundled)
    assert validate(tokenizer_dir=explicit)['tokenizer_dir'] == str(explicit)

    (bundled / 'tokenizer.json').write_bytes(b'incorrect tokenizer bytes')
    with pytest.raises(ValueError, match='SHA256 for tokenizer.json'):
        validate(tokenizer_dir=None)
    with pytest.raises(FileNotFoundError):
        validate(tokenizer_dir=base.parent / 'does-not-exist')


@pytest.mark.parametrize('variant', ('BF16', 'Q8_0', 'Q4_K_M'))
def test_native_base_variants_use_content_hash_and_read_base_once(native_assets, variant):
    validate, base, checksum, hashed_assets = native_assets
    variants = dict(BF16='1' * 64, Q8_0='2' * 64, Q4_K_M='3' * 64)
    variants[variant] = checksum.upper()
    verified = validate(base_gguf_sha256='f' * 64, base_gguf_variants=variants)
    assert verified['base_gguf_sha256'] == checksum
    assert verified['base_gguf_variant'] == variant
    assert hashed_assets[-1] == base and hashed_assets.count(base) == 1


def test_native_base_legacy_manifest_validates_without_variant(native_assets):
    validate, base, checksum, hashed_assets = native_assets
    verified = validate()
    assert verified['base_gguf_sha256'] == checksum
    assert 'base_gguf_variant' not in verified
    assert hashed_assets[-1] == base and hashed_assets.count(base) == 1


@pytest.mark.parametrize('use_public_weights', (False, True))
def test_native_base_variant_accepts_both_registered_weight_files(native_assets, use_public_weights):
    validate, base, local_checksum, hashed_assets = native_assets
    public_weights = b'test public weights'
    public_checksum = sha256(public_weights).hexdigest()
    if use_public_weights:
        base.write_bytes(public_weights)
    verified = validate(base_gguf_variants={
        'BF16': 'a' * 64, 'Q8_0': [local_checksum, public_checksum.upper()], 'Q4_K_M': 'b' * 64,
    })
    assert verified['base_gguf_variant'] == 'Q8_0'
    assert verified['base_gguf_sha256'] == (public_checksum if use_public_weights else local_checksum)
    assert hashed_assets[-1] == base and hashed_assets.count(base) == 1


@pytest.mark.parametrize('variants', (
    None, [], {}, {'Q3_K_M': 'a' * 64}, {'BF16': 'g' * 64},
    {'BF16': 'a' * 63}, {'BF16': 123}, {'BF16': 'a' * 64, 'Q8_0': 'A' * 64},
    {'BF16': []}, {'BF16': ['a' * 64, None]}, {'BF16': ['a' * 64, 'g' * 64]},
    {'BF16': ['a' * 64, 'A' * 64]}, {'BF16': ['a' * 64, 'b' * 64], 'Q8_0': ['A' * 64]},
))
def test_native_base_malformed_variants_disallow_legacy_fallback(native_assets, variants):
    validate, base, _, hashed_assets = native_assets
    with pytest.raises(ValueError, match='base_gguf_variants'):
        validate(base_gguf_variants=variants)
    assert base not in hashed_assets


@pytest.mark.parametrize('registered', ('f' * 64, ['f' * 64, 'b' * 64]))
def test_native_base_variants_reject_unregistered_content_despite_filename(native_assets, registered):
    validate, base, _, hashed_assets = native_assets
    with pytest.raises(ValueError, match='SHA256'):
        validate(base_gguf_variants={'Q4_K_M': registered})
    assert hashed_assets[-1] == base and hashed_assets.count(base) == 1


def test_native_base_variants_hash_small_assets_first(native_assets):
    validate, base, checksum, hashed_assets = native_assets
    with pytest.raises(ValueError, match='spark17_head.dll'):
        validate(base_gguf_variants={'BF16': checksum}, head_dll_sha256='f' * 64)
    assert base not in hashed_assets


def test_native_head_matches_release_numerical_fixture(paired_model):
    runtime_dir = os.environ.get('PRIVACY_NATIVE_TEST_RUNTIME')
    if not runtime_dir:
        pytest.skip('set PRIVACY_NATIVE_TEST_RUNTIME to a built native runtime')
    np = pytest.importorskip('numpy')
    from privacy_inference.runtime.native import NativeHead, _library_paths, _read_fp32_tensors

    fixtures = ROOT / 'tests/fixtures'
    fixture = _read_fp32_tensors(fixtures / 'head_reference.safetensors', names=['features', 'reference_logits'])
    reference = json.loads((fixtures / 'head_reference.json').read_text('utf8'))
    _, head_library = _library_paths(Path(runtime_dir))
    head = NativeHead(head_library, paired_model / 'entity_head.safetensors', 0)
    try:
        np.testing.assert_allclose(head.scores(fixture['features']), fixture['reference_logits'], rtol=1e-5, atol=3e-5)
        assert [(item.start, item.end, item.label) for item in head.predict(fixture['features'])] == [
            (start, end, head.labels.index(label)) for start, end, label in reference['reference_decoded']
        ]
    finally:
        head.close()

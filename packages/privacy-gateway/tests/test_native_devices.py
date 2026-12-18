from pathlib import Path

import pytest

from privacy_inference.runtime import native


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    class StubBackbone:
        available = [('Metal', 'metal')]
        placed = 28
        failure = None
        events = []

        @staticmethod
        def load_library(path):
            return object()

        @classmethod
        def devices(cls, library):
            cls.events.append('enumerate')
            return cls.available

        def __init__(self, library, base, adapter, threads, *, device, gpu_layers):
            self.device = device
            self.gpu_layers = gpu_layers
            self.events.append(('load', device))

        def close(self):
            self.events.append(('close', self.device))

        def placement(self):
            return {'device': self.device, 'gpu_layers': self.placed, 'total_layers': 28}

    class StubHead:
        def __init__(self, *args):
            pass

        def close(self):
            pass

    def warmup(model):
        device = model.backbone.device
        StubBackbone.events.append(('probe', device))
        if StubBackbone.failure:
            raise StubBackbone.failure()

    (tmp_path / 'system_prompt.txt').write_text('synthetic prompt', encoding='utf8')
    monkeypatch.setattr(native, 'validate_native_assets', lambda *args, **kwargs: {'tokenizer_dir': tmp_path})
    monkeypatch.setattr(native, 'load_manifest', lambda *args, **kwargs: {'threshold': 0})
    monkeypatch.setattr(native, 'NativePrompt', lambda *args: None)
    monkeypatch.setattr(native, 'NativeHead', StubHead)
    monkeypatch.setattr(native, 'NativeBackbone', StubBackbone)
    monkeypatch.setattr(native.NativeEntityModel, 'warmup', warmup)
    monkeypatch.setattr(native.sys, 'platform', 'darwin')
    return StubBackbone, lambda **kwargs: native.NativeEntityModel(
        tmp_path / 'base.gguf', weights_dir=tmp_path, native_runtime=tmp_path, **kwargs)


def test_auto_selects_probed_metal_device(runtime):
    bridge, construct = runtime
    with construct() as model:
        assert model.device == 'Metal'
        assert model.startup_details['backend'] == 'metal'
        assert model.startup_details['acceleration_probed'] is True
        assert model.startup_details['fallback_reason'] is None
        assert model.startup_details['gpu_layers'] == 28
    assert bridge.events == ['enumerate', ('load', 'Metal'), ('probe', 'Metal'), ('close', 'Metal')]


def test_auto_closes_failed_accelerator_before_cpu_fallback(runtime):
    bridge, construct = runtime
    bridge.failure = lambda: native.NativeDeviceError('accelerator_probe_failed')
    with construct() as model:
        assert model.device == 'cpu'
        assert model.startup_details['backend'] == 'cpu'
        assert model.startup_details['fallback_reason'] == 'accelerator_probe_failed'
    assert bridge.events == ['enumerate', ('load', 'Metal'), ('probe', 'Metal'), ('close', 'Metal'),
                             ('load', 'cpu'), ('close', 'cpu')]


def test_auto_checks_the_actual_offloaded_layers(runtime):
    bridge, construct = runtime
    bridge.placed = 0
    with construct() as model:
        assert model.device == 'cpu'
        assert model.startup_details['fallback_reason'] == 'accelerator_offload_unavailable'
    assert ('probe', 'Metal') not in bridge.events


def test_explicit_cpu_does_not_probe_available_accelerator(runtime):
    bridge, construct = runtime
    with construct(device='cpu') as model:
        assert model.device == 'cpu'
        assert model.startup_details['fallback_reason'] is None
    assert bridge.events == [('load', 'cpu'), ('close', 'cpu')]


def test_auto_does_not_treat_contract_failure_as_device_failure(runtime):
    bridge, construct = runtime
    bridge.failure = lambda: ValueError('GGUF tokenizer IDs differ')
    with pytest.raises(ValueError, match='tokenizer'):
        construct()
    assert bridge.events == ['enumerate', ('load', 'Metal'), ('probe', 'Metal'), ('close', 'Metal')]


def test_explicit_metal_failure_never_loads_cpu(runtime):
    bridge, construct = runtime
    bridge.failure = lambda: native.NativeDeviceError('accelerator_probe_failed')
    with pytest.raises(native.NativeDeviceError, match='accelerator_probe_failed'):
        construct(device='Metal')
    assert ('load', 'cpu') not in bridge.events


def test_auto_uses_cpu_with_a_legacy_cpu_bridge(runtime):
    bridge, construct = runtime
    bridge.available = []
    with construct() as model:
        assert model.device == 'cpu'
        assert model.startup_details['fallback_reason'] == 'no_compatible_accelerator'
    assert bridge.events == ['enumerate', ('load', 'cpu'), ('close', 'cpu')]


def test_bad_asset_hash_never_reaches_device_selection(runtime, monkeypatch):
    bridge, construct = runtime

    def invalid_assets(*args, **kwargs):
        raise ValueError('asset SHA256 mismatch')

    monkeypatch.setattr(native, 'validate_native_assets', invalid_assets)
    with pytest.raises(ValueError, match='SHA256'):
        construct()
    assert bridge.events == []


def test_native_library_names_follow_host_platform(monkeypatch):
    monkeypatch.setattr(native.sys, 'platform', 'darwin')
    assert native._library_paths(Path('runtime')) == (
        Path('runtime/libspark17_backbone.dylib'), Path('runtime/libspark17_head.dylib'))
    monkeypatch.setattr(native.sys, 'platform', 'win32')
    assert native._library_paths(Path('runtime')) == (
        Path('runtime/spark17_backbone.dll'), Path('runtime/spark17_head.dll'))


@pytest.mark.parametrize(("device", "probe_failure", "expected"), [
    ("cpu", None, ["verify_assets", "load_model"]),
    ("auto", None, ["verify_assets", "load_model", "warmup"]),
    ("auto", native.NativeDeviceError, ["verify_assets", "load_model", "warmup", "load_model"]),
])
def test_native_progress_reports_only_actual_load_and_gpu_warmup(runtime, device, probe_failure, expected):
    bridge, construct = runtime
    bridge.failure = probe_failure
    stages = []
    with construct(device=device, progress=stages.append):
        pass
    assert stages == expected

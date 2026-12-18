from pathlib import Path
import importlib.util
import pytest
import yaml


def test_embedded_config_resolves_model_paths_without_url(tmp_path, monkeypatch):
    from privacy_gateway.config import Settings
    p = tmp_path / 'config.yaml'
    p.write_text(yaml.safe_dump({'pipeline': 'harness', 'local_llm': {
        'backend': 'embedded', 'base_model_path': '../base', 'model_package_path': './pair'}}), encoding='utf8')
    monkeypatch.setenv('PRIVACY_GATEWAY_CONFIG_PATH', str(p))
    settings = Settings.load()
    assert settings.local_llm_backend == 'embedded'
    assert settings.local_llm_base_model_path == (tmp_path / '../base').resolve()
    assert settings.local_llm_model_package_path == tmp_path / 'pair'
    assert settings.local_llm_base_url is None


@pytest.mark.asyncio
async def test_gateway_embedded_backend_preserves_rules_and_occurrence_boundaries(tmp_path, monkeypatch):
    assert importlib.util.find_spec('privacy_inference.client') is not None, 'Independent inference layer missing'
    from privacy_gateway import runtime
    from privacy_gateway.config import Settings
    from privacy_inference.rendering import restore
    class Backend:
        model = 'unit'
        async def predict_chunk(self, text): return [dict(start=0, end=2, text='张三', label='person')]
        async def close(self): pass
    monkeypatch.setattr(runtime, 'build_embedded_backend', lambda settings: Backend())
    p = tmp_path / 'config.yaml'
    p.write_text(yaml.safe_dump({'local_llm': {'backend':'embedded','base_model_path':'base','model_package_path':'pair'}}), encoding='utf8')
    monkeypatch.setenv('PRIVACY_GATEWAY_CONFIG_PATH', str(p))
    service, enabled = runtime.build_service(Settings.load())
    try:
        text = '张三和张三 password=synthetic-secret'
        output = (await service.redact(text, tenant='default', request_id='unit', amount_generalization=None)).body
        assert '和张三' in output['redacted_text']
        assert 'synthetic-secret' not in output['redacted_text']
        assert restore(output['redacted_text'], output['replacement_map']) == text
        assert enabled == {'rules', 'local_llm'}
    finally: await service.close()


@pytest.mark.asyncio
async def test_legacy_generation_api_retains_configurable_longer_windows():
    import httpx
    from privacy_gateway.detectors.local_llm import LocalLLMDetector
    def handler(request):
        return httpx.Response(200,json={'choices':[{'message':{'content':'[]'}}]})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        detector=LocalLLMDetector(base_url='http://unit/v1',model='unit',client=http,
            response_protocol='entity_list',input_protocol='text',max_chunk_chars=4000)
        assert await detector.detect('甲'*4100)==[]

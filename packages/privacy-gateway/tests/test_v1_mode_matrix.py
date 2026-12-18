"""Both pipelines over both actual transports; synthetic engine, no full base load."""
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
import threading

import httpx
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize('pipeline',['model_only','harness'])
@pytest.mark.parametrize('transport',['api','embedded'])
async def test_complete_pipeline_transport_matrix(pipeline,transport,monkeypatch):
    from privacy_inference.embedded import EmbeddedBackend
    from privacy_inference.api import APIBackend
    from privacy_inference.client import ModelClient
    from privacy_inference.rendering import restore
    from privacy_inference.server import create_app
    root=Path(__file__).resolve().parents[1]
    # The transport/renderer matrix exercises a synthetic engine, not released assets.
    monkeypatch.setattr('privacy_inference.embedded.load_manifest',
                        lambda *args, **kwargs: dict(model_id='synthetic'))
    events=[]
    class Engine:
        def __init__(self):events.append(('load',threading.get_ident()))
        def predict_chunk(self,text):
            events.append(('predict',threading.get_ident()))
            start=text.index('张三')
            return [dict(start=start,end=start+2,label='person',text=text[start:start+2])]
        def close(self):events.append(('close',threading.get_ident()))
    embedded=EmbeddedBackend(root/'unused-base',root/'unused-package',engine_factory=Engine)
    async with AsyncExitStack() as stack:
        http=None
        if transport=='api':
            app=create_app(embedded,api_key='synthetic-key')
            await stack.enter_async_context(app.router.lifespan_context(app))
            http=await stack.enter_async_context(httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://unit'))
            backend=APIBackend('http://unit/v1',embedded.model,api_key='synthetic-key',client=http)
        else:backend=embedded
        if pipeline=='harness':
            from privacy_gateway import runtime
            from privacy_gateway.config import Settings
            monkeypatch.setattr(runtime,'build_embedded_backend',lambda settings:embedded)
            settings=replace(Settings.load(),local_llm_backend=transport,
                local_llm_base_url='http://unit/v1',local_llm_api_key='synthetic-key',local_llm_model=embedded.model)
            processor,_=runtime.build_service(settings)
            if http is not None:
                detector=processor._orchestrator._detectors['local_llm']
                detector._client=http;detector._owns_client=False
        else:processor=ModelClient(backend)
        text='😀张三和张三 password=synthetic-secret'
        try:
            if pipeline=='harness':
                output=(await processor.redact(text,tenant='default',request_id='matrix',amount_generalization=None)).body
                assert 'synthetic-secret' not in output['redacted_text']
            else:
                output=await processor.redact(text)
                assert output['redacted_text']=='😀<SENSITIVE:1>和张三 password=synthetic-secret'
            assert '和张三' in output['redacted_text']
            assert restore(output['redacted_text'],output['replacement_map'])==text
        finally:await processor.close()
    assert [x[0] for x in events]==['load','predict','close']
    assert len({x[1] for x in events})==1

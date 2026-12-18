"""Optional single-model HTTP adapter. Model implementation lives in the runtime."""
from contextlib import asynccontextmanager
import hmac
import re
import time
import uuid

from .protocol import InferenceError, validate_entities


def create_app(backend, *, api_key=None):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    state = {'ready': False}
    @asynccontextmanager
    async def lifespan(app):
        try:
            if hasattr(backend, 'start'):
                await backend.start()
            state['ready'] = True
            yield
        finally:
            state['ready'] = False
            await backend.close()
    app = FastAPI(title='Spark 1.7B entity detector', lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    def error(status, code):
        return JSONResponse(status_code=status, content={'error': {'code': code}})
    def authorized(request):
        return api_key is None or hmac.compare_digest(
            request.headers.get('authorization','').encode(), ('Bearer ' + api_key).encode())
    async def health(request):
        return JSONResponse(status_code=200 if state['ready'] else 503,
            content=dict(ready=state['ready'], model=backend.model, response_protocol='entity_spans'))
    async def models(request):
        if not authorized(request): return error(401, 'invalid_api_key')
        return dict(object='list', data=[dict(id=backend.model, object='model', owned_by='local')])
    async def entities(request):
        if not authorized(request): return error(401, 'invalid_api_key')
        if not state['ready']: return error(503, 'service_unavailable')
        try: body = await request.json()
        except Exception: return error(422, 'invalid_json')
        if not isinstance(body, dict) or set(body) - {'text','request_id'}:
            return error(422, 'invalid_request')
        text, rid = body.get('text'), body.get('request_id')
        if not isinstance(text, str) or not text or len(text) > 2000:
            return error(422, 'invalid_text_or_length')
        if rid is not None and (not isinstance(rid, str) or not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,128}', rid)):
            return error(422, 'invalid_request_id')
        started = time.perf_counter()
        try:
            result = validate_entities(text, await backend.predict_chunk(text))
        except InferenceError as exc:
            return error(429 if 'queue' in str(exc).lower() else 503, 'queue_full' if 'queue' in str(exc).lower() else 'inference_failed')
        except Exception:
            return error(503, 'inference_failed')
        return dict(model=backend.model, request_id=rid or uuid.uuid4().hex, entities=result,
                    processing_seconds=time.perf_counter() - started)
    for endpoint in (health, models, entities): endpoint.__annotations__['request'] = Request
    app.add_api_route('/healthz', health, methods=['GET'])
    app.add_api_route('/v1/models', models, methods=['GET'])
    app.add_api_route('/v1/entities', entities, methods=['POST'])
    return app


def serve(options, *, host='127.0.0.1', port=18320):
    if options['backend'] != 'embedded':
        raise ValueError('serve requires --backend embedded')
    if host not in ('127.0.0.1', 'localhost', '::1') and not options['api_key']:
        raise ValueError('Set PRIVACY_GATEWAY_LOCAL_LLM_API_KEY for non-loopback serving')
    from .configuration import backend_from_options
    import uvicorn
    app = create_app(backend_from_options(options), api_key=options['api_key'])
    uvicorn.run(app, host=host, port=port, workers=1, reload=False, access_log=False)

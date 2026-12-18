"""Optional local backend. The model owner thread imports and starts the engine."""
import asyncio
import json
from pathlib import Path
import sys

from .manifest import load_manifest
from .protocol import validate_entities
from .worker import ModelWorker


class EmbeddedBackend:
    def __init__(self, base_model_path, model_package_path, *, device='auto', cpu_threads=2,
                 queue_capacity=64, engine='torch', native_runtime=None, tokenizer_path=None,
                 prefix_cache=True, warmup=False, engine_factory=None, progress=None):
        if base_model_path is None or model_package_path is None:
            raise ValueError('Embedded backend requires base_model_path and model_package_path')
        if engine not in ('torch', 'llama_cpp'):
            raise ValueError('Embedded engine must be torch or llama_cpp')
        self.base_model_path = Path(base_model_path).expanduser().resolve()
        self.model_package_path = Path(model_package_path).expanduser().resolve()
        self.manifest = load_manifest(self.model_package_path, verify_files=False)
        self.model = self.manifest['model_id']
        if engine_factory is None:
            if engine == 'llama_cpp':
                if native_runtime is None:
                    raise ValueError('llama_cpp requires --native-runtime or local_llm.native_runtime')
                runtime_path = Path(native_runtime).expanduser().resolve()
                tokenizer_dir = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else None

                def engine_factory():
                    from .runtime.native import NativeDeviceError, NativeEntityModel

                    nonlocal progress
                    progress_options = {'progress': progress} if progress is not None else {}
                    progress = None
                    model = None
                    try:
                        model = NativeEntityModel(
                            self.base_model_path, weights_dir=self.model_package_path,
                            native_runtime=runtime_path, tokenizer_dir=tokenizer_dir,
                            device=device, cpu_threads=cpu_threads, prefix_cache=prefix_cache,
                            **progress_options,
                        )
                        if warmup and model.startup_details['backend'] == 'cpu':
                            model.warmup()
                    except BaseException as exc:
                        if model is not None:
                            model.close()
                        detail = str(exc) if isinstance(exc, NativeDeviceError) else type(exc).__name__
                        print(f'Native model startup failed ({detail})', file=sys.stderr, flush=True)
                        raise
                    detail = json.dumps(model.startup_details, separators=(',', ':'))
                    print(f'Native model ready {detail}', file=sys.stderr, flush=True)
                    return model
            else:
                if warmup:
                    raise ValueError('warmup currently requires the llama_cpp engine')

                def engine_factory():
                    from .runtime.model import SensitiveEntityModel

                    return SensitiveEntityModel(self.base_model_path, weights_dir=self.model_package_path,
                                                device=device, cpu_threads=cpu_threads)
        self.worker = ModelWorker(engine_factory, capacity=queue_capacity)

    async def start(self):
        await asyncio.to_thread(self.worker.start)

    async def predict_chunk(self, text):
        await self.start()
        entities = await asyncio.wrap_future(self.worker.submit(text))
        return validate_entities(text, entities)

    async def close(self):
        await asyncio.to_thread(self.worker.close)

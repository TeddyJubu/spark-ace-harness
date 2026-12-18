"""One owner thread loads, runs and closes one model; bounded waiting queue."""
from concurrent.futures import Future
import queue
import threading

from .protocol import InferenceError


class ModelWorker:
    def __init__(self, engine_factory, capacity=64):
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError('queue_capacity must be in [1,64]')
        self.factory = engine_factory
        self.queue = queue.Queue(capacity)
        self.lock = threading.Lock()
        self.ready, self.stopping = threading.Event(), threading.Event()
        self.thread = None
        self.startup_failed = False

    def start(self):
        with self.lock:
            if self.stopping.is_set():
                raise InferenceError('Model worker is closed')
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name='privacy-model-owner', daemon=False)
                self.thread.start()
        self.ready.wait()
        if self.startup_failed:
            raise InferenceError('Local model initialization failed; verify model files and inference dependencies')

    def _run(self):
        engine = None
        try:
            try:
                engine = self.factory()
            except Exception:
                self.startup_failed = True
                return
            finally:
                self.ready.set()
            while not self.stopping.is_set():
                try:
                    item = self.queue.get(timeout=.1)
                except queue.Empty:
                    continue
                text, future = item
                try:
                    if not future.set_running_or_notify_cancel():
                        continue
                    if self.stopping.is_set():
                        future.set_exception(InferenceError('Model worker is closed'))
                        continue
                    try:
                        value = engine.predict_chunk(text)
                        future.set_result(value)
                    except Exception:
                        future.set_exception(InferenceError('Local model inference failed'))
                finally:
                    self.queue.task_done()
                    text = None
        finally:
            while True:
                try:
                    _, future = self.queue.get_nowait()
                except queue.Empty:
                    break
                if not future.done():
                    future.set_exception(InferenceError('Model worker is closed'))
                self.queue.task_done()
            if engine is not None:
                engine.close()

    def submit(self, text):
        with self.lock:
            if not self.ready.is_set() or self.startup_failed or self.stopping.is_set():
                raise InferenceError('Model worker is unavailable')
            future = Future()
            try:
                self.queue.put_nowait((text, future))
            except queue.Full:
                raise InferenceError('Model queue is full') from None
            return future

    def close(self):
        with self.lock:
            self.stopping.set()
            thread = self.thread
        if thread is not None:
            thread.join()

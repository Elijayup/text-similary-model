

import concurrent.futures
import logging
import queue
import time

from backend import TextSimilarityBackend
from py_common.model_executor import ModelProcessError, WorkerPoolExecutor
from py_common.model_executor.metrics import *


class TextSimilarityModel:
    def __init__(self, config):
        backend = TextSimilarityBackend(config['model_type'], config['model_path'])
        self._executor = WorkerPoolExecutor(
            backend=backend,
            max_workers=config["max_workers"],
            max_queue_size=config["max_queue_size"],
            max_batch_size=config["max_batch_size"],
            batching_timeout=config["batching_timeout"])

    def check_text_similar(
            self, text, from_source, caller, timeout=5):
        start_time = time.time()
        try:
            fs = self._executor.submit(
                text,
                extra={
                    "from_source": from_source
                })
            
            # TODO fs.set_exception()会当作超时处理
            return {"res": {"error_code": 0, "result": fs.result(timeout=timeout)}}
        except queue.Full:
            logging.error("Executor busy")
            MODEL_EXECUTOR_QUEUE_FULL_COUNTER.labels(caller).inc()
            return {"res": {"error_code": 2, "result": []}}
        except concurrent.futures.TimeoutError:
            logging.error(
                "Timeout to wait result, text=%s",
                text, time.time() - start_time)
            MODEL_EXECUTOR_TIMEOUT_COUNTER.labels(caller).inc()
            return {"res": {"error_code": 3, "result": []}}
        except ModelProcessError as e:
            logging.error(
                "Failed to run text=%s", text, e)
            MODEL_EXECUTOR_EXCEPTION_COUNTER.labels(caller).inc()
            return {"res": {"error_code": 4, "result": []}}

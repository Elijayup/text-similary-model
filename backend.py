import os

import logging
import pickle
import metrics
import time
import threading 
from typing import List
from sentence_transformers import SentenceTransformer
from py_common.model_executor import ModelProcessError
from py_common.model_executor import Task
from py_common.model_executor.backends.torchscript import TorchScriptBackend
from py_common.model_executor import ModelProcessError, WorkerPoolExecutor

class EmptyBackend(TorchScriptBackend): 
    def __init__(self, model_name: str, model_path: str):
        super().__init__(model_name, model_path)
        logging.info(f"using model name={model_name}, path={model_path}")
        self.engine = None

class TextSimilarityBackend(EmptyBackend):
    def initialize(self) -> bool:
        self.engine = SentenceTransformer(self.model_path,local_files_only=True,device='cuda:0')#
        logging.info("TextSimilarity engine initialized")
        return True

    def preprocess(self, tasks: List[Task]) -> bool:
        tic = time.time() 
        for task in tasks:
            task.model_input = {'text': task.request}
        return True
    
    def process(self, tasks: List[Task]) -> bool:
        tic = time.time()
        inputs =[t.model_input['text'] for t in tasks]
        logging.info(f"process start inputs: {inputs}")

        batch_embeddings = self.engine.encode(inputs,batch_size=512,show_progress_bar=True,normalize_embeddings=True)
        for task, batch_embedding in zip(tasks, batch_embeddings):
            task.model_output = batch_embedding
            task.response = batch_embedding
        logging.info(f"process end inputs: {inputs}")
        return True

    def postprocess(self, tasks: List[Task]) -> bool: 
        return True

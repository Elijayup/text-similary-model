import triton_python_backend_utils as pb_utils
import json
import torch
import asyncio
from torch.nn import functional as F
from transformers import AutoTokenizer
from py_common.config import Config
from py_common.utils.timestat import TimeStator
from py_common.logger import logger_v2
from torch.utils.dlpack import from_dlpack, to_dlpack
import logging

base_path = "/models/bls/1"
config_file = f"{base_path}/conf/bls.conf"
config = Config()
config.load(config_file)
config['logger']['billions'] = True####
logger_v2.init_log_v2(config['logger'])
logging.getLogger('asyncio').setLevel(logging.WARNING)

# 延迟初始化
tokenizer = None
stopwords = set([])

def get_tokenizer():
    global tokenizer
    if tokenizer is None:
        logging.info("[INIT] Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(f"{base_path}/text-similarity/")
        logging.info("[INIT] Tokenizer loaded.")
    return tokenizer

def process_batch(text_list, max_len=512):
    tok = get_tokenizer()
    inputs = tok(text_list, padding=True, truncation=True, return_tensors='pt')
    # padding到 max_len
    input_ids = F.pad(inputs['input_ids'], (0, max_len - inputs['input_ids'].shape[1]), 'constant', 0)
    attention_mask = F.pad(inputs['attention_mask'], (0, max_len - inputs['attention_mask'].shape[1]), 'constant', 0)
    token_type_ids = F.pad(inputs.get('token_type_ids', torch.zeros_like(input_ids)), (0, max_len - inputs['input_ids'].shape[1]), 'constant', 0)
    return input_ids.int(), attention_mask.int(), token_type_ids.int()

class TritonPythonModel:
    def initialize(self, args):
        logging.info("[INIT] Initializing model...")
        self.model_config = json.loads(args['model_config'])
        self.time_stator = TimeStator()
        self.config = Config()
        try:
            self.config.load(config_file)
            logging.info("[INIT] Config loaded.")
        except Exception as e:
            logging.error("[ERROR] Config load failed:", exc_info=True)
        logging.info("[INIT] Model initialization complete.")

    async def execute(self, requests):
        responses = []
        text_list = []

        logging.info(f"[EXEC] Received {len(requests)} requests.")

        # 收集所有输入文本
        for request in requests:
            try:
                text_in = pb_utils.get_input_tensor_by_name(request, "input")
                text_in_batch = from_dlpack(text_in.to_dlpack()).numpy()
                for text_np in text_in_batch:
                    text = text_np.tobytes().decode("utf-8")
                    text_list.append(text)
            except Exception as e:
                logging.error("[ERROR] Input processing failed:", exc_info=True)

        if not text_list:
            logging.warning("[EXEC] No valid input, returning empty responses.")
            for _ in requests:
                responses.append(pb_utils.InferenceResponse())
            return responses

        logging.info("[EXEC] Processing batch of size: %d", len(text_list))

        # 批量处理
        input_ids_list, attention_mask_list, token_type_ids_list = process_batch(text_list)
        logging.info("[EXEC] Batch tokenization complete. Preparing inference request...")

        # 开始计时
        self.time_stator.begin("infer")

        try:
            infer_request = pb_utils.InferenceRequest(
                model_name='text_similarity',
                requested_output_names=["logits"],
                inputs=[
                    pb_utils.Tensor.from_dlpack("input_ids", to_dlpack(input_ids_list.contiguous())),
                    pb_utils.Tensor.from_dlpack("attention_mask", to_dlpack(attention_mask_list.contiguous())),
                    pb_utils.Tensor.from_dlpack("token_type_ids", to_dlpack(token_type_ids_list.contiguous()))
                ])
            inference_responses = await asyncio.gather(infer_request.async_exec())
            self.time_stator.end("infer")
            logging.info("[EXEC] Inference executed, duration=%dms", self.time_stator.interval("infer"))
        except Exception as e:
            logging.error("[ERROR] Inference request failed:", exc_info=True)
            inference_responses = []

        # 检查是否超时（5秒为例）
        if self.time_stator.interval("infer") > 5000:
            logging.error("[ERROR] Inference timeout, duration=%dms", self.time_stator.interval("infer"))
            for _ in requests:
                responses.append(pb_utils.InferenceResponse())
            return responses

        # 处理返回结果
        for inference_response in inference_responses:
            try:
                if inference_response.has_error():
                    logging.error("[ERROR] Inference response error: %s", inference_response.error().message())
                    continue

                model_output_tensor = pb_utils.get_output_tensor_by_name(inference_response, "logits")
                embedding = from_dlpack(model_output_tensor.to_dlpack()).to(torch.float)
                embedding_list = embedding.tolist()

                for emb, text in zip(embedding_list, text_list):
                    result = {'value': {"logits": emb}}
                    output = torch.ByteTensor(list(bytes(json.dumps(result), 'utf8')))
                    output_res = pb_utils.Tensor.from_dlpack("output", to_dlpack(output))
                    responses.append(pb_utils.InferenceResponse(output_tensors=[output_res]))
                    logging.info("[EXEC] Processed text: %s..., emb_len: %d", text[:20], len(emb))
            except Exception as e:
                logging.error("[ERROR] Response processing failed:", exc_info=True)

        logging.info("[EXEC] Total responses: %d", len(responses))
        return responses

    def finalize(self):
        logging.info("[FINALIZE] Cleaning up Triton model...")

logger_v2.deinit_log()
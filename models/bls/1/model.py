import triton_python_backend_utils as pb_utils
import json
import torch
import numpy as np
import asyncio
import io as StringIO
import datetime
import re
import logging
import traceback
import torch.nn.functional as F
from torch.nn import functional as F
from py_common.logger import init_log_v2
from py_common.config import Config
from py_common.utils.timestat import TimeStator
from transformers import AutoTokenizer, AutoModel, AutoConfig
from torch.utils.dlpack import from_dlpack
from torch.utils.dlpack import to_dlpack

base_path = "/models/bls/1"####
config_file = "{base_path}/conf/bls.conf".format(base_path=base_path)
config = Config()
config.load(config_file)
config['logger']['billions'] = False####
init_log_v2(config['logger'])
logging.getLogger('asyncio').setLevel(logging.WARNING)
stopwords = set([])

BGE_MODEL_PATH = '{base_path}/text-similarity/'.format(base_path=base_path)
tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_PATH)

def process(text):
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors='pt')
    inputs_detach = {k: v.detach().cpu().numpy() for k, v in inputs.items()}
    # logging.info(f"input_ids {inputs_detach['input_ids']} ,attention {inputs_detach['attention_mask']} token {inputs_detach['token_type_ids']} ")
    return (inputs_detach['input_ids'], inputs_detach['attention_mask'], inputs_detach['token_type_ids'])

class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args['model_config'])
        self.time_stator = TimeStator()

    # You must add the Python 'async' keyword to the beginning of `execute`
    # function if you want to use `async_exec` function.
    async def execute(self, requests):
        responses = []
        # Every Python backend must iterate over everyone of the requests
        # and create a pb_utils.InferenceResponse for each of them.
        input_ids_list = torch.empty(0).int()
        attention_mask_list = torch.empty(0).int()
        token_type_ids_list = torch.empty(0).int()
        text_list = []
        for request in requests:
            #try:
            input_texts = []
            try:
                text_in = pb_utils.get_input_tensor_by_name(request, "input")
                text_in_batch = from_dlpack(text_in.to_dlpack()).numpy()
                for idx, text_np in enumerate(text_in_batch):
                    text_in_bytes = StringIO.BytesIO(text_np)
                    text = text_in_bytes.getvalue().decode("utf-8")
                    text_list.append(text)
                    input_ids, attention_mask, token_type_ids = process(text)
                    max_len = 512 ####
                    input_ids = torch.tensor(input_ids, dtype=torch.int32)
                    input_ids = F.pad(input_ids, (0, max_len - input_ids.shape[1]), 'constant', 0)
                    input_ids_list = torch.cat((input_ids_list, input_ids), dim=0)
                    attention_mask = torch.tensor(attention_mask, dtype=torch.int32)
                    attention_mask = F.pad(attention_mask, (0, max_len - attention_mask.shape[1]), 'constant', 0)
                    attention_mask_list = torch.cat((attention_mask_list, attention_mask), dim=0)
                    token_type_ids = torch.tensor(token_type_ids, dtype=torch.int32)
                    token_type_ids = F.pad(token_type_ids, (0, max_len - token_type_ids.shape[1]), 'constant', 0)
                    token_type_ids_list = torch.cat((token_type_ids_list, token_type_ids), dim=0)
                    
                #logging.info(f"input_ids {input_ids_list} attention_mask {attention_mask_list} token {token_type_ids_list}  ")
            except Exception as e:
                logging.error("tranf input failed.",exc_info=True)
            self.time_stator.begin("infer")
            inference_response_awaits = []
        logging.info(f"requests {len(requests)}, text_list {text_list}")

        try:
            infer_request = pb_utils.InferenceRequest(
                    model_name='text_similarity',
                    requested_output_names=["logits"],
                    inputs=[pb_utils.Tensor.from_dlpack("input_ids", to_dlpack(input_ids_list.contiguous())),
                        pb_utils.Tensor.from_dlpack("attention_mask", to_dlpack(attention_mask_list.contiguous())),
                        pb_utils.Tensor.from_dlpack("token_type_ids", to_dlpack(token_type_ids_list.contiguous()))
                    ])
            inference_response_awaits.append(infer_request.async_exec())

            inference_responses = await asyncio.gather(
                *inference_response_awaits)
            self.time_stator.end("infer")
        except Exception as e:
            logging.error("tranf request failed.",exc_info=True)

        try:
            logging.info(f"inference_responses {len(inference_responses)}", )
            for infer_response, text in zip(inference_responses, text_list):
                if infer_response.has_error():
                    logging.error("bls text similary infer failed, input={input}, error={e}".format(input=text, e=infer_response.error().message()))
                    result = dict()
                    value = list()
                    result['value'] = value
                    output = torch.ByteTensor(list(bytes(json.dumps(result), 'utf8')))
                    output_res = pb_utils.Tensor.from_dlpack("output", to_dlpack(output))
                    inference_response = pb_utils.InferenceResponse(output_tensors=[output_res])
                    responses.append(inference_response)
                    # return responses
                    continue

                model_output_tensor = pb_utils.get_output_tensor_by_name(
                    infer_response, "logits")
                result = dict()
                embedding = from_dlpack(model_output_tensor.to_dlpack()).to(torch.float)
                logging.info(f"text {text} embedding {embedding[0:10]}")
                embedding =embedding.tolist()
                result['value'] = {"logits": embedding }
                                # timeout
                if self.time_stator.interval('infer') > 5000:
                    logging.error('bls infer timeout, duration={duration}, input={input}, output={output}'.format(duration=self.time_stator.interval('infer'), input=text, output=result))
                    raise pb_utils.TritonModelException('bls infer timeout, duration={duration}, input={input}, output={output}'.format(duration=self.time_stator.interval('infer'), input=text, output=result))
                else:
                    logging.info('bls infer duration={duration}, input={input}, output={output}'.format(duration=self.time_stator.debug_info(), input=text, output="success"))
                output = torch.ByteTensor(list(bytes(json.dumps(result), 'utf8')))
                output_res = pb_utils.Tensor.from_dlpack("output", to_dlpack(output))

                inference_response = pb_utils.InferenceResponse(output_tensors=[output_res])
                responses.append(inference_response)
        except Exception as e:
            result['value'] = value
            output = torch.ByteTensor(list(bytes(json.dumps(result), 'utf8')))
            output_res = pb_utils.Tensor.from_dlpack("output", to_dlpack(output))
            inference_response = pb_utils.InferenceResponse(output_tensors=[output_res])
            responses.append(inference_response)
            logging.error("response process failed",exc_info=True)

        logging.info(f"len requests {len(requests)}, len responses {len(responses)}")
            #except Exception as e:
            #    logging.error('Exception on bls, input={input}, error={e}'.format(input=text, e=traceback.format_exc()))

        # You should return a list of pb_utils.InferenceResponse. Length
        # of this list must match the length of `requests` list.
        return responses

    def finalize(self):
        print('Cleaning up...')
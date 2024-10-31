from tritonclient.utils import *
import tritonclient.grpc as grpcclient
import argparse
import sys
from py_common.utils.timestat import TimeStator
import torch
import json
import time
import traceback

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
def infer_req(text):
    try:
        triton_client = grpcclient.InferenceServerClient(appid="ai.blackhit.text-similary-model", verbose=False)
        text_data = np.frombuffer(text.encode("utf-8"), dtype='uint8')
        text_data = np.expand_dims(text_data, axis=0)
        inputs = [
            grpcclient.InferInput("input", text_data.shape,
                                np_to_triton_dtype(text_data.dtype))
        ]
        inputs[0].set_data_from_numpy(text_data)

        outputs = [
            grpcclient.InferRequestedOutput("output"),
        ]
        response = triton_client.infer(model_name='bls',
                                    inputs=inputs,
                                    outputs=outputs,
                                    timeout=100)

        # result = response.get_response()
        output_data = response.as_numpy("output")
        output_data = output_data.astype(np.byte).tobytes()
        # print(type())
        result = json.loads( output_data.decode('utf-8'))
        print("text", text, ' result', result['value']['logits'][0][:10])
        return None
    except Exception as e :
        traceback.print_exc()  # 打印完整的堆栈跟踪

        return None
    # print(time_stator.debug_info())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",
                        type=str, required=False,
                        default="bls",
                        help="Model name")
    parser.add_argument("--image",
                        type=str,
                        required=False,
                        help="Path to the image")
    parser.add_argument('-v', "--verbose",
                        action="store_true",
                        required=False,
                        default=False,
                        help='Enable verbose output')
    args = parser.parse_args()

    time_stator = TimeStator()

    #text = '习大大\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01俄罗斯,战斗民族,乌克兰'
    text_list = ['只是对比而言好一些，敢不受制约说点不一样的观点就已经很强了', '乌军总司令直言：我拜读过俄军总参谋长的所有著作', '俄罗斯,战斗民族,乌克兰', '我拜读过俄军总参谋长的所有著作']
    # for text in text_list:
    # text = '只是对比而言好一些，敢不受制约说点不一样的观点就已经很强了'
    pool = ThreadPoolExecutor(max_workers=1)
    list_ = []
    for i in range(100):
        import random 
        idx = random.randint(0,3)
        fs = pool.submit(infer_req, text_list[idx])  
        list_.append(fs)
    for fs in list_:
        f = fs.result(timeout=10)
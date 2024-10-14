from tritonclient.utils import *
import tritonclient.http as httpclient
import argparse
import sys
from py_common.utils.timestat import TimeStator
import torch
import numpy as np
#np.set_printoptions(threshold=np.inf)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name",
                        type=str, required=False,
                        default="bls_exp",
                        help="Model name")
    parser.add_argument("--image",
                        type=str,
                        required=False,
                        help="Path to the image")
    parser.add_argument("--url",
                        type=str,
                        required=False,
                        default="localhost:8000",
                        help="Inference server URL. Default is localhost:8000.")
    parser.add_argument('-v', "--verbose",
                        action="store_true",
                        required=False,
                        default=False,
                        help='Enable verbose output')
    args = parser.parse_args()

    try:
        triton_client = httpclient.InferenceServerClient(url=args.url, verbose=args.verbose)
    except Exception as e:
        print("channel creation failed: " + str(e))
        sys.exit(1)

    time_stator = TimeStator()

    #text = '习大大\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01俄罗斯,战斗民族,乌克兰'
    text = '只是对比而言好一些，敢不受制约说点不一样的观点就已经很强了\x01-\x01网易新闻已封禁\x01网易新闻,封禁,社会'
    text_data = np.frombuffer(text.encode("utf-8"), dtype='uint8')
    text_data = np.expand_dims(text_data, axis=0)
    #print(text_data.shape)
    #text_data.tofile('input/input')
    time_stator.begin("check_tm")
    inputs = [
        httpclient.InferInput("input", text_data.shape,
                              np_to_triton_dtype(text_data.dtype))
    ]
    inputs[0].set_data_from_numpy(text_data)

    outputs = [
        httpclient.InferRequestedOutput("output"),
    ]
    
    response = triton_client.infer(model_name=args.model_name,
                                   inputs=inputs,
                                   outputs=outputs)

    result = response.get_response()
    time_stator.end("check_tm")
    output_data = response.as_numpy("output")
    output_data = output_data.astype(np.byte).tobytes()
    print(output_data.decode('utf-8'))
    print(time_stator.debug_info())
    sys.exit(0)

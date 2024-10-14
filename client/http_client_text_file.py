from tritonclient.utils import *
import tritonclient.http as httpclient
import argparse
import sys
from py_common.utils.timestat import TimeStator
import torch
import numpy as np
#np.set_printoptions(threshold=np.inf)

def infer(text):
    time_stator = TimeStator()

    #text = '习大大\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01俄罗斯,战斗民族,乌克兰'
    text_data = np.frombuffer(text.encode("utf-8"), dtype='uint8')
    text_data = np.expand_dims(text_data, axis=0)
    #print(text_data.shape)
    #print(text_data)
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
    
    response = triton_client.infer(model_name='bls_exp',
                                   inputs=inputs,
                                   outputs=outputs)

    result = response.get_response()
    time_stator.end("check_tm")
    output_data = response.as_numpy("output")
    output_data = output_data.astype(np.byte).tobytes()
    output = output_data.decode('utf-8')
    #print(time_stator.debug_info())
    return output


def infer_new(text):
    time_stator = TimeStator()

    #text = '习大大\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01向敌人学习？乌军总司令直言：我拜读过俄军总参谋长的所有著作\x01俄罗斯,战斗民族,乌克兰'
    text_data = np.frombuffer(text.encode("utf-8"), dtype='uint8')
    text_data = np.expand_dims(text_data, axis=0)
    #print(text_data.shape)
    #print(text_data)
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
    
    response = triton_client.infer(model_name='bls_exp_new',
                                   inputs=inputs,
                                   outputs=outputs)

    result = response.get_response()
    time_stator.end("check_tm")
    output_data = response.as_numpy("output")
    output_data = output_data.astype(np.byte).tobytes()
    output = output_data.decode('utf-8')
    #print(time_stator.debug_info())
    return output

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

    idx = 0
    file_path = 'reply_20230905.csv'
    output_file_path = 'reply_20230905_result.csv'
    with open(file_path , 'r') as f, open(output_file_path, 'w') as fw:
        lines = f.readlines()
        for line in lines:
            try:
                idx += 1
                inputs = line.rstrip('\n').split('","')
                rpid = inputs[0].replace('"', '')
                input = '\x01'.join(inputs[1:]).replace('"', '')
                output = infer(input)
                output_new = infer_new(input)
                print("idx: {idx}".format(idx=idx))
                fw.write('\t'.join([rpid, input, output, output_new]) + '\n')
            except:
                pass
    
    sys.exit(0)

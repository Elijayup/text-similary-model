#!/bin/bash
set -x
# copy configs
mkdir -p /models
mkdir -p /tmp/multiproc-tmp
cp -r models/* /models
# copy models
aws --quiet --endpoint-url=http://jssz-inner-boss.bilibili.co s3 sync s3://ai_models/lenna_pic/bge_large_zh_v1_5 /models
# run server
cd /opt/tritonserver/bin
CUDA_VISIBLE_DEVICES=0 ./tritonserver --model-repository=/models --log-info=1 --log-warning=1 --log-error=1

#CUDA_VISIBLE_DEVICES=0 python build_engine_bert.py --onnx bge_zh_v1_5.onnx --engine bge_zh_v1_5.engine --dynamic_batch_size 1,16,128 --minShapes="input_ids:1x512,token_type_ids:1x512,attention_mask:1x512"  --optShapes="input_ids:16x512,token_type_ids:16x512,attention_mask:16x512" --maxShapes="input_ids:32x512,token_type_ids:32x512,attention_mask:32x512" --precision fp16 --calib_input ./demo
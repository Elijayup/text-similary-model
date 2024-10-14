#!/bin/bash
set -x
# copy configs
mkdir -p /models
cp -r models/* /models
# copy models
aws --quiet --endpoint-url=http://jssz-inner-boss.bilibili.co s3 sync s3://ai_models/bge_large_zh_v1_5 /models
# run server
cd /opt/tritonserver/bin
CUDA_VISIBLE_DEVICES=0 ./tritonserver --model-repository=/models --log-info=1 --log-warning=1 --log-error=1
import requests
import argparse
import time
import os
import sys
from py_common.rpc import GrpcClient
sys.path.append(os.path.abspath('/workspace/text-similary-model/proto'))

from proto import text_audit_pb2
from proto import text_audit_pb2_grpc

client = GrpcClient('ai.blackhit.text-similary-model')
def query_text(text):
    text

    req = text_audit_pb2.SyncTextSimilarityRequest(
        text=text,
        from_source="text",
        type="000")

    node, channel = client.get_channel()
    while node is None:
        node, channel = client.get_channel()
        time.sleep(1)

    stub = text_audit_pb2_grpc.TextSimilarityAuditStub(channel)
    response = stub.text_similarity_sync(req, timeout=10)
    print(response.results)

import argparse

if __name__ == "__main__":

    # 创建解析器
    parser = argparse.ArgumentParser(description="-t text")

    parser.add_argument("-t", "--text", type=str, help="text",default=None)

    # 解析命令行参数
    args = parser.parse_args()
    # print(f"{args.cid}, {args.query}")
    text = args.text

    query_text(text)
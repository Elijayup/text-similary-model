
# -*- coding: utf-8 -*-

import logging

from model import TextSimilarityModel
from proto import text_audit_pb2
from proto import text_audit_pb2_grpc
from py_common.rpc import GrpcServer
from py_common.utils import signal_util
import json
import grpc


class TextSimilarityService(text_audit_pb2_grpc.TextSimilarityAuditServicer):
    def __init__(self, config):
        self._model_type = config["model_type"]
        self._text_similarity_timeout = config["text_similarity_timeout"]
        self._text_similarity_model = TextSimilarityModel(config)

    def text_similarity_sync(self, request, context):
        try:
            logging.info(f'[req] text={request.text}, from_source={request.from_source}, type={request.type}')
            result = self._text_similarity_model.check_text_similar(
                request.text,
                request.from_source,
                context.peer(),
                self._text_similarity_timeout)
            logging.info(f'[rsp] text={request.text}, from_source={request.from_source}, res={res}')
            error_code = result['res'].get("error_code", -2)
            if error_code != 0: 
                logging.error(f'error code not 0, {result}')
                detail = {"error_code": error_code, "model_type": self._model_type}
                context.set_details(json.dumps(detail))
                context.set_code(grpc.StatusCode.UNAVAILABLE)
                logging.warn(f'error code not 0, {detail}')
                return text_audit_pb2.SyncTextSimilarityResult(err_code=error_code, model_type=request.from_source)
            else:
                return text_audit_pb2.SyncTextSimilarityResult(err_code=0,model_type=request.from_source, results=result['res']['result'])
        except Exception as e:
            logging.fatal("Unknown exception %s", e, exc_info=True)
            detail = {"error_code":4, "model_type":self._model_type}
            context.set_details(json.dumps(detail))
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            return text_audit_pb2.SyncTextSimilarityResult(
                err_code=4, model_type=self._model_type)


def run_model_server(config):
    server = GrpcServer({"max_workers": config["max_grpc_workers"]})
    text_audit_pb2_grpc.add_TextSimilarityAuditServicer_to_server(
        TextSimilarityService(config), server)
    server.add_insecure_port(f"0.0.0.0:{config['grpc_port']}")
    server.start()

    logging.info("%s model service started.", config["model_type"])
    server.wait_for_termination()

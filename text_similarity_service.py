# -*- coding: utf-8 -*-

import logging
import os
import sys
import metrics
from download import download_model
from py_common.config import g_config
from py_common.logger import logger_v2
from py_common.boss import BossClient


config_path = os.path.join(
    os.environ.get("CONF_PATH", "./conf"), "application.toml")
g_config.load(config_path)
logger_v2.init_log_v2(g_config["logger"])

model_type = os.environ.get("MODEL_TYPE", "")
if model_type != "":
    g_config["model_type"] = model_type

from model_service import run_model_server

if "prometheus_multiproc_dir" not in os.environ:
    os.environ["prometheus_multiproc_dir"] = "/tmp/multiproc-tmp"
os.makedirs(os.environ["prometheus_multiproc_dir"], exist_ok=True)

from py_common.metrics.multiprocess import MultiCollectorPrometheusMetrics

if __name__ == '__main__':

    if download_model(g_config):
        logging.info("download model success")
    else:
        logging.info("download model failed")

    # 启动监控服务
    metrics = MultiCollectorPrometheusMetrics()
    metrics.start_http_server(port=g_config["monitor_port"])

    run_model_server(g_config)

# -*- coding: utf-8 -*-

import os

if "prometheus_multiproc_dir" not in os.environ:
    os.environ["prometheus_multiproc_dir"] = "/tmp/multiproc-tmp"
os.makedirs(os.environ["prometheus_multiproc_dir"], exist_ok=True)

from prometheus_client import Counter, Histogram, Gauge

LENNA_NAMESPACE = "lenna"
LENNA_SUBSYSTEM = "text_similarity"

# 审核视频消息状态指标
AUDIT_MSG_COUNTER = Counter(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="audit_msg_total",
    documentation="video audit message count.",
    labelnames=("status",)
)

# 模型请求响应状态指标
MODEL_REQ_COUNTER = Counter(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="model_req_total",
    documentation="model request count.",
    labelnames=("model", "type", "stage")
)

# 视频帧数量统计直方图
VIDEO_FRAMES_HISTOGRAM = Histogram(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="video_frames",
    documentation="video frame count.",
    buckets=(
        5, 10, 25, 50, 100, 250,
        500, 1000, 2500, 5000,
        10000, 20000, float("inf")),
    labelnames=("type",)
)

# 处理错误/异常指标
ERROR_COUNTER = Counter(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="error_total",
    documentation="error counter.",
    labelnames=("type",)
)

# 模型处理错误指标
MODEL_ERROR_COUNTER = Counter(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="model_error_total",
    documentation="model error counter.",
    labelnames=("model", "type", "reason")
)

PROCESS_COUNT = Gauge(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="process_cnt",
    documentation="Porcess Count.",
    labelnames=(),
    multiprocess_mode="max",
)

QUEUE_SIZE = Gauge(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="queue_size",
    documentation="内部各队列的size.",
    labelnames=("queue_name",),
    multiprocess_mode="livesum",
)

# 各阶段处理延迟指标（自databus始）
PROCESS_DELAY = Histogram(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="delay_s",
    documentation="echo process stage time(s).",
    buckets=(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 18, 20,
        23, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
        80, 85, 90, 95, 100, 110, 120, 130, 140, 150,
        160, 170, 180, 190, 200, 250, 300, 400, 500, 600,
        700, 800, 900, 1000, 2500, 5000, 10000, 20000, float("inf")),
    labelnames=("stage",)
)

# 各阶段处理延迟指标（自databus始，单独某阶段）
PROCESS_DELAY_SINGLE = Histogram(
    namespace=LENNA_NAMESPACE,
    subsystem=LENNA_SUBSYSTEM,
    name="single_delay_s",
    documentation="echo process stage time(s).",
    buckets=(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 18, 20,
        23, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
        80, 85, 90, 95, 100, 110, 120, 130, 140, 150,
        160, 170, 180, 190, 200, 250, 300, 400, 500, 600,
        700, 800, 900, 1000, 2500, 5000, 10000, 20000, float("inf")),
    labelnames=("stage",)
)

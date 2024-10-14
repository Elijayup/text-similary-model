#!/bin/bash
set -x
# run perf
perf_analyzer -m bls --concurrency-range 1:8 --input-data input --shape input:218
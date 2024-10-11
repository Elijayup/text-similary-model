#!/usr/bin/env bash

python -m grpc_tools.protoc --python_out=. --grpc_python_out=. -I. proto/text_audit.proto
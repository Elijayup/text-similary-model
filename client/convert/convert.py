# coding: UTF-8
import time
import torch
import pickle as pkl
import sys
import re
import os
import subprocess
import numpy as np
from importlib import import_module
import torch.nn.functional as F
import collections
import unicodedata
import six
import models
import torch.nn as nn
import pickle
import json

class Classifier(nn.Module):
    """ Classifier with Transformer """
    def __init__(self, cfg, n_labels):
        super().__init__()
        self.transformer = models.Transformer(cfg)
        self.fc = nn.Linear(cfg.dim, cfg.dim)
        self.activ = nn.Tanh()
        # self.drop = nn.Dropout(cfg.p_drop_hidden)
        self.classifier = nn.Linear(cfg.dim, 5)
        self.cfg = cfg
    def pooling(self, token_embeddings, input_mask):
        input_mask_expanded = input_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1)
        return sum_embeddings / sum_mask
    def forward(self, input_ids, segment_ids, input_mask):
        h = self.transformer(input_ids, segment_ids, input_mask)
        # pooled_h = self.activ(self.fc(h[:,0]))
        pooled_h = self.activ(self.fc(self.pooling(h,input_mask)))  # (B, H)
        logits = self.classifier(pooled_h)
        return logits

config_path = 'config'
# with open(os.path.join(config_path, 'pinyin_map.json'), encoding='utf8') as fin:
#     pinyin_dict = json.load(fin)
# with open(os.path.join(config_path, 'pinyin2tensor_simple.json'), encoding='utf8') as fin:
#     pinyin2tensor = json.load(fin)
model_cfg='bert_base_mt.json'

model_cfg = models.Config.from_json(model_cfg)
model = Classifier(model_cfg, 22)
print('load model file')
#model.load_state_dict(torch.load('saved/finetune_v2_5_2/epoch_2.pt'))
model.load_state_dict(torch.load('epoch_4.pt'))
model.eval()
model.cuda()

max_len = 200
input_ids = torch.load("input_ids.pt").to('cuda')
input_mask = torch.load("input_mask.pt").to('cuda')
segment_ids = torch.load("segment_ids.pt").to('cuda')
input_ids = F.pad(input_ids, (0, max_len - input_ids.shape[1]), 'constant', 0)
segment_ids = F.pad(segment_ids, (0, max_len - segment_ids.shape[1]), 'constant', 0)
input_mask = F.pad(input_mask, (0, max_len - input_mask.shape[1]), 'constant', 0)

print(f"{input_ids.dtype=}, {input_ids.shape=}")
print(f"{input_mask.dtype=}, {input_mask.shape=}")
print(f"{segment_ids.dtype=}, {segment_ids.shape=}")
output = model(input_ids, segment_ids, input_mask)
print(f"{output.shape=}")
print(output)

torch.onnx.export(model,
                  (input_ids, segment_ids, input_mask),
                  "reply_risk_rank_exp.onnx",
                  verbose=False,
                  opset_version=13,
                  do_constant_folding=True,
                  input_names=['input_ids', 'segment_ids', 'input_mask'],
                  output_names=['logits'],
                  dynamic_axes={'input_ids': {0: 'batch_size'},
                                'segment_ids': {0: 'batch_size'},
                                'input_mask': {0: 'batch_size'}})


#torch.onnx.export(model, (input_ids, segment_ids, input_mask), "reply_risk_rank_exp.onnx", verbose=False, input_names=['input_ids', 'segment_ids', 'input_mask'], output_names=['logits'], dynamic_axes={'input_ids': [0, 1], 'segment_ids': [0, 1], 'input_mask': [0, 1]})
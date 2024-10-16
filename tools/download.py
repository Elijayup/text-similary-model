import os
import logging
from py_common.boss import BossClient


from py_common.config import g_config
config_path = "/workspace/text-similary-model/conf/application.toml"
g_config.load(config_path)
skynet_boss =  BossClient(g_config['boss_pub_skynet'])
model_boss  =  BossClient(g_config['boss_pub_model'])

model_conf_list = skynet_boss.list_objects()
for path in model_conf_list:
    object_ = skynet_boss.get_object(path)
    model_boss.put_object(object_, path)
    print(path)

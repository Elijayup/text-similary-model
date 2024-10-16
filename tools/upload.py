import os
import logging
from py_common.boss import BossClient


from py_common.config import g_config
config_path = "/workspace/text-similary-model/conf/application.conf"
g_config.load(config_path)
boss_client = BossClient(g_config['boss_pub'])
boss_client.upload_file("/workspace/text-similary-model/tools/model/1_Pooling/config.json")
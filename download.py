import os
import logging
from py_common.boss import BossClient


#服务启动前先下载好模型文件
def download_model(config, model_boss_path =None):
    try:
        model_path = config['model_path']
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        boss_client = BossClient(config['boss_pub'])
        model_conf_list = boss_client.list_objects()
        for conf in model_conf_list:
            boss_client.download_file(conf,os.path.join(model_path, conf))

        model_conf_list = boss_client.list_objects('1_Pooling')
        for conf in model_conf_list:
            boss_client.download_file(os.path.join('1_Pooling', conf),os.path.join(model_path, '1_Pooling', conf))
        return True
    except Exception as e:
        logging.error(f"download model failed", exc_info=False)
        return False
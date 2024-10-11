
import os
import sys
from py_common.model_executor import ModelProcessError, WorkerPoolExecutor
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(current_dir, '..')))

from backend import TextSimilarityBackend
if __name__ == '__main__':
    backend = TextSimilarityBackend('TextSimilarityBackend', '/workspace/malice/models')
    _executor = WorkerPoolExecutor(
            backend=backend,
            max_workers=1,
            max_queue_size=512,
            max_batch_size=512,
            batching_timeout=1)
    fs_list = []
    for i in range(10):
        word = 'ni hao zhe shi yi ge hen hao de ce shi li zi xi wang ni ke yi jie shou zhe ci tiao zhan '
        word = word*i
        print(len(word))
        fs = _executor.submit(word)
        fs_list.append(fs)
    for fs in fs_list:
        res = fs.result(timeout=10)
        print(res)
    print('end')
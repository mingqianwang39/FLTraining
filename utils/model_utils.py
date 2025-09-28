import json
import numpy as np
import os
import torch
import torch.nn as nn

IMAGE_SIZE = 28
IMAGE_PIXELS = IMAGE_SIZE * IMAGE_SIZE
NUM_CHANNELS = 1

# ===================== GTSRB 配置（由 main.py 在运行时写入） =====================
# 例如在 main.py 中：
#   import flearn.utils.model_utils as mu
#   mu.GTSRB_CONF = {'num_users':100, 'iid':False, 'alpha':0.5, 'seed':42, 'root':'data', 'img_size':32}
GTSRB_CONF = {
    'num_users': 100,
    'iid': False,
    'alpha': 0.5,
    'seed': 42,
    'root': 'data',
    'img_size': 32,
}


# ============================================================================

def suffer_data(data):
    data_x = data['x']
    data_y = data['y']
    # randomly shuffle data
    np.random.seed(100)
    rng_state = np.random.get_state()
    np.random.shuffle(data_x)
    np.random.set_state(rng_state)
    np.random.shuffle(data_y)
    return (data_x, data_y)


def batch_data(data, batch_size):
    '''
    data is a dict := {'x': [numpy array], 'y': [numpy array]} (on one client)
    returns x, y, which are both numpy array of length: batch_size
    '''
    data_x = data['x']
    data_y = data['y']

    # randomly shuffle data
    np.random.seed(100)
    rng_state = np.random.get_state()
    np.random.shuffle(data_x)
    np.random.set_state(rng_state)
    np.random.shuffle(data_y)

    # loop through mini-batches
    for i in range(0, len(data_x), batch_size):
        batched_x = data_x[i:i + batch_size]
        batched_y = data_y[i:i + batch_size]
        yield (batched_x, batched_y)


def get_random_batch_sample(data_x, data_y, batch_size):
    num_parts = len(data_x) // batch_size + 1
    if (len(data_x) > batch_size):
        batch_idx = np.random.choice(list(range(num_parts + 1)))
        sample_index = batch_idx * batch_size
        if (sample_index + batch_size > len(data_x)):
            return (data_x[sample_index:], data_y[sample_index:])
        else:
            return (data_x[sample_index: sample_index + batch_size], data_y[sample_index: sample_index + batch_size])
    else:
        return (data_x, data_y)


def get_batch_sample(data, batch_size):
    data_x = data['x']
    data_y = data['y']

    np.random.seed(100)
    rng_state = np.random.get_state()
    np.random.shuffle(data_x)
    np.random.set_state(rng_state)
    np.random.shuffle(data_y)

    batched_x = data_x[0:batch_size]
    batched_y = data_y[0:batch_size]
    return (batched_x, batched_y)


# ===================== 新增：GTSRB 数据读取实现 =====================
def _to_numpy_stack(dataset):
    """把 torchvision Dataset 转成 (N, C, H, W) float32 和 (N,) int64。"""
    X_list, y_list = [], []
    for i in range(len(dataset)):
        xi, yi = dataset[i]  # xi: Tensor [C,H,W], yi: int
        # 保证在 CPU 上
        if torch.is_tensor(xi):
            xi = xi.cpu().numpy()
        X_list.append(xi)
        y_list.append(int(yi))
    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y

def read_data_gtsrb():
    """
    返回 (clients, groups, train_data, test_data)
    - clients: [uid1, uid2, ...]
    - groups: []
    - train_data: {uid: {'x': ndarray(Ni,3,32,32), 'y': ndarray(Ni,)}}
    - test_data : {uid: {'x': ndarray(Nt,3,32,32), 'y': ndarray(Nt,)}}
    """
    from data.GTSRB.get_gtsrb_datasets import get_gtsrb_datasets
    from utils.sampling_gtsrb import gtsrb_iid, gtsrb_noniid_dirichlet
    from torch.utils.data import Subset

    cfg = GTSRB_CONF or {}
    root = cfg.get('root', 'data')
    img_size = int(cfg.get('img_size', 32))
    num_users = int(cfg.get('num_users', 100))
    iid = bool(cfg.get('iid', False))
    alpha = float(cfg.get('alpha', 0.5))
    seed = int(cfg.get('seed', 42))

    cls_whitelist = cfg.get('class_whitelist', None)  # list[int]或None
    rng = np.random.default_rng(seed)

    # 1) 加载原始数据集
    train_set, test_set = get_gtsrb_datasets(root=root, img_size=img_size)

    # 2) 类别白名单筛选 + 标签重映射  (把原始标签映射到 0..K-1)
    remap = None
    if cls_whitelist and len(cls_whitelist) > 0:
        cls_sorted = sorted(set(int(c) for c in cls_whitelist))
        remap = {c: i for i, c in enumerate(cls_sorted)}

        keep_train = [i for i in range(len(train_set)) if int(train_set[i][1]) in remap]
        keep_test  = [i for i in range(len(test_set))  if int(test_set[i][1])  in remap]
        train_set = Subset(train_set, keep_train)
        test_set  = Subset(test_set, keep_test)

    # 3) 联邦划分（在已筛选后的训练集上进行）
    if iid:
        parts = gtsrb_iid(train_set, num_users=num_users, seed=seed)
    else:
        parts = gtsrb_noniid_dirichlet(train_set, num_users=num_users, alpha=alpha, seed=seed)

    # 4) 打包为原框架需要的返回结构；必要时重映射标签
    clients = [f'Client_{i}' for i in range(num_users)]
    groups = []

    # 全局测试集（共享一份）
    X_test, y_test = _to_numpy_stack(test_set)
    if remap is not None:
        y_test = np.array([remap[int(y)] for y in y_test], dtype=np.int64)

    train_data, test_data = {}, {}
    for i, uid in enumerate(clients):
        idxs = sorted(list(parts.get(i, [])))
        if len(idxs) > 0:
            X = np.stack([train_set[j][0].cpu().numpy() if torch.is_tensor(train_set[j][0]) else train_set[j][0]
                          for j in idxs], axis=0).astype(np.float32)
            ys = [int(train_set[j][1]) for j in idxs]
            if remap is not None:
                y = np.array([remap[v] for v in ys], dtype=np.int64)
            else:
                y = np.array(ys, dtype=np.int64)
        else:
            X = np.zeros((0, 3, img_size, img_size), dtype=np.float32)
            y = np.zeros((0,), dtype=np.int64)
        train_data[uid] = {'x': X, 'y': y}
        test_data[uid]  = {'x': X_test, 'y': y_test}

    # 调试信息
    try:
        tr_lens = [len(v['x']) for v in train_data.values()]
        using = f"{cls_whitelist}" if cls_whitelist else "ALL"
        print(f"[GTSRB/read_data] users={num_users}, iid={iid}, alpha={alpha}, seed={seed}, "
              f"train_min={min(tr_lens) if tr_lens else 0}, train_max={max(tr_lens) if tr_lens else 0}, "
              f"train_total={sum(tr_lens)}, test={len(X_test)}, classes={using}")
    except Exception:
        pass

    return clients, groups, train_data, test_data


# def read_data_gtsrb():
#     """
#     返回 (clients, groups, train_data, test_data)
#     - clients: [uid1, uid2, ...]
#     - groups: []
#     - train_data: {uid: {'x': ndarray(Ni,3,32,32), 'y': ndarray(Ni,)}}
#     - test_data : {uid: {'x': ndarray(Nt,3,32,32), 'y': ndarray(Nt,)}}
#     """
#     # ✅ 正确导入函数，而不是模块
#     from data.GTSRB.get_gtsrb_datasets import get_gtsrb_datasets
#     from utils.sampling_gtsrb import gtsrb_iid, gtsrb_noniid_dirichlet
#     from torch.utils.data import Subset
#
#     cfg = GTSRB_CONF or {}
#     root = cfg.get('root', 'data')
#     img_size = int(cfg.get('img_size', 32))
#     num_users = int(cfg.get('num_users', 100))
#     iid = bool(cfg.get('iid', False))
#     alpha = float(cfg.get('alpha', 0.5))
#     seed = int(cfg.get('seed', 42))
#
#     class_whitelist = cfg.get('class_whitelist', None)  # list[int] 或 None
#     train_fraction = float(cfg.get('train_fraction', 0.0))
#     train_limit = int(cfg.get('train_limit', 0))
#     test_limit = int(cfg.get('test_limit', 0))
#     every_k = int(cfg.get('every_k', 0))
#     max_per_client = int(cfg.get('max_per_client', 0))
#
#     rng = np.random.default_rng(seed)
#
#     # 1) 加载原始数据集
#     train_set, test_set = get_gtsrb_datasets(root=root, img_size=img_size)
#
#     # 2) （可选）按类别白名单筛选
#     if class_whitelist:
#         cls_set = set(int(c) for c in class_whitelist)
#         keep_train = [i for i in range(len(train_set)) if int(train_set[i][1]) in cls_set]
#         keep_test  = [i for i in range(len(test_set))  if int(test_set[i][1])  in cls_set]
#         train_set = Subset(train_set, keep_train)
#         test_set  = Subset(test_set, keep_test)
#
#     # 3) （可选）对训练集做步长抽样/比例抽样/上限裁剪（按此优先级）
#     def subsample_indices(n, *, every_k=0, frac=0.0, limit=0):
#         idxs = np.arange(n)
#         if every_k and every_k > 1:
#             idxs = idxs[::every_k]
#         if 0.0 < frac < 1.0:
#             m = max(1, int(len(idxs) * frac))
#             idxs = rng.choice(idxs, size=m, replace=False)
#         if limit and len(idxs) > limit:
#             idxs = rng.choice(idxs, size=limit, replace=False)
#         return np.sort(idxs)
#
#     if every_k > 1 or (0.0 < train_fraction < 1.0) or train_limit > 0:
#         keep = subsample_indices(len(train_set), every_k=every_k, frac=train_fraction, limit=train_limit)
#         train_set = Subset(train_set, keep.tolist())
#
#     if test_limit and test_limit > 0:
#         keep_t = np.arange(len(test_set))
#         if len(keep_t) > test_limit:
#             keep_t = rng.choice(keep_t, size=test_limit, replace=False)
#         test_set = Subset(test_set, np.sort(keep_t).tolist())
#
#     # 4) 联邦划分（在已缩小后的训练集上进行）
#     if iid:
#         parts = gtsrb_iid(train_set, num_users=num_users, seed=seed)
#     else:
#         parts = gtsrb_noniid_dirichlet(train_set, num_users=num_users, alpha=alpha, seed=seed)
#
#     # 5) （可选）限制每客户端的训练样本数
#     if max_per_client and max_per_client > 0:
#         for k, v in parts.items():
#             idxs = list(v)
#             if len(idxs) > max_per_client:
#                 parts[k] = set(rng.choice(idxs, size=max_per_client, replace=False))
#
#     # 6) 统一为原框架需要的返回结构
#     clients = [f'Client_{i}' for i in range(num_users)]
#     groups = []
#
#     # 全局测试集共享
#     X_test, y_test = _to_numpy_stack(test_set)
#
#     train_data, test_data = {}, {}
#     for i, uid in enumerate(clients):
#         idxs = sorted(list(parts.get(i, [])))
#         if len(idxs) > 0:
#             X = np.stack([train_set[j][0].cpu().numpy() if torch.is_tensor(train_set[j][0]) else train_set[j][0]
#                           for j in idxs], axis=0).astype(np.float32)
#             y = np.array([int(train_set[j][1]) for j in idxs], dtype=np.int64)
#         else:
#             X = np.zeros((0, 3, img_size, img_size), dtype=np.float32)
#             y = np.zeros((0,), dtype=np.int64)
#         train_data[uid] = {'x': X, 'y': y}
#         test_data[uid]  = {'x': X_test, 'y': y_test}
#
#     # 调试信息
#     try:
#         tr_lens = [len(v['x']) for v in train_data.values()]
#         print(f"[GTSRB/read_data] users={num_users}, iid={iid}, alpha={alpha}, seed={seed}, "
#               f"train_min={min(tr_lens) if tr_lens else 0}, train_max={max(tr_lens) if tr_lens else 0}, "
#               f"train_total={sum(tr_lens)}, test={len(X_test)}, "
#               f"classes={class_whitelist if class_whitelist else 'ALL'}, "
#               f"frac={train_fraction}, limit={train_limit}, every_k={every_k}, "
#               f"max_per_client={max_per_client}, test_limit={test_limit}")
#     except Exception:
#         pass
#
#     return clients, groups, train_data, test_data

# def read_data_gtsrb():
#     """
#     返回 (clients, groups, train_data, test_data)
#     - clients: [uid1, uid2, ...]（字符串）
#     - groups: []（未用）
#     - train_data: {uid: {'x': ndarray(Ni,3,32,32), 'y': ndarray(Ni,)}}
#     - test_data : {uid: {'x': ndarray(Nt,3,32,32), 'y': ndarray(Nt,)}}
#     """
#     from data.GTSRB.get_gtsrb_datasets import get_gtsrb_datasets  # 确保此处大小写正确
#     from utils.sampling_gtsrb import gtsrb_iid, gtsrb_noniid_dirichlet
#
#     cfg = GTSRB_CONF
#     root = cfg.get('root', 'data')  # 使用 GTSRB_CONF 中的路径配置
#     img_size = int(cfg.get('img_size', 32))
#     num_users = int(cfg.get('num_users', 100))
#     iid = bool(cfg.get('iid', False))
#     alpha = float(cfg.get('alpha', 0.5))
#     seed = int(cfg.get('seed', 42))
#
#     # 1) 加载数据集（自动下载）
#     train_set, test_set = get_gtsrb_datasets(root=root, img_size=img_size)
#
#     # 2) 联邦划分
#     if iid:
#         parts = gtsrb_iid(train_set, num_users=num_users, seed=seed)
#     else:
#         parts = gtsrb_noniid_dirichlet(train_set, num_users=num_users, alpha=alpha, seed=seed)
#
#     # 3) 统一的返回结构（与原 JSON 读取保持一致）
#     clients = [f'Client_{i}' for i in range(num_users)]
#     groups = []
#
#     # 全局测试集按常见做法：每个客户端共享同一份测试集
#     X_test, y_test = _to_numpy_stack(test_set)
#
#     train_data, test_data = {}, {}
#     for i, uid in enumerate(clients):
#         idxs = sorted(list(parts.get(i, [])))
#         if len(idxs) > 0:
#             X = np.stack([train_set[j][0].cpu().numpy() if torch.is_tensor(train_set[j][0]) else train_set[j][0]
#                           for j in idxs], axis=0).astype(np.float32)
#             y = np.array([int(train_set[j][1]) for j in idxs], dtype=np.int64)
#         else:
#             # 兜底（极端 Dirichlet 情况）
#             X = np.zeros((0, 3, img_size, img_size), dtype=np.float32)
#             y = np.zeros((0,), dtype=np.int64)
#         train_data[uid] = {'x': X, 'y': y}
#         test_data[uid] = {'x': X_test, 'y': y_test}
#
#     # 便于调试的打印
#     try:
#         tr_lens = [len(v['x']) for v in train_data.values()]
#         print(f"[GTSRB/read_data] users={num_users}, iid={iid}, alpha={alpha}, seed={seed}, "
#               f"train_min={min(tr_lens) if tr_lens else 0}, train_max={max(tr_lens) if tr_lens else 0}, "
#               f"test={len(X_test)}")
#     except Exception:
#         pass
#
#     return clients, groups, train_data, test_data


# ============================================================

def read_data(dataset):
    '''parses data in given train and test data directories

    assumes:
    - the data in the input directories are .json files with
        keys 'users' and 'user_data'
    - the set of train set users is the same as the set of test set users

    Return:
        clients: list of client ids
        groups: list of group ids; empty list if none found
        train_data: dictionary of train data
        test_data: dictionary of test data
    '''
    # 优先处理 GTSRB：不走 JSON，而是直接用 torchvision + 划分
    if str(dataset).lower() == 'gtsrb':
        return read_data_gtsrb()

    # 其余数据集：保持原有 JSON 文件读取逻辑
    train_data_dir = os.path.join('data', dataset, 'data', 'train')
    test_data_dir = os.path.join('data', dataset, 'data', 'test')
    clients = []
    groups = []
    train_data = {}
    test_data = {}

    train_files = os.listdir(train_data_dir)
    train_files = [f for f in train_files if f.endswith('.json')]
    for f in train_files:
        file_path = os.path.join(train_data_dir, f)
        with open(file_path, 'r') as inf:
            cdata = json.load(inf)
        clients.extend(cdata['users'])
        if 'hierarchies' in cdata:
            groups.extend(cdata['hierarchies'])
        train_data.update(cdata['user_data'])

    test_files = os.listdir(test_data_dir)
    test_files = [f for f in test_files if f.endswith('.json')]
    for f in test_files:
        file_path = os.path.join(test_data_dir, f)
        with open(file_path, 'r') as inf:
            cdata = json.load(inf)
        test_data.update(cdata['user_data'])

    clients = list(sorted(train_data.keys()))

    return clients, groups, train_data, test_data


def read_user_data(index, data, dataset):
    id = data[0][index]
    train_data = data[2][id]
    test_data = data[3][id]
    X_train, y_train, X_test, y_test = train_data['x'], train_data['y'], test_data['x'], test_data['y']
    if (dataset == "Mnist"):
        X_train, y_train, X_test, y_test = train_data['x'], train_data['y'], test_data['x'], test_data['y']
        X_train = torch.Tensor(X_train).view(-1, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE).type(torch.float32)
        y_train = torch.Tensor(y_train).type(torch.int64)
        X_test = torch.Tensor(X_test).view(-1, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE).type(torch.float32)
        y_test = torch.Tensor(y_test).type(torch.int64)
    elif (dataset == "Linear_synthetic"):
        X_train = torch.Tensor(X_train).type(torch.float32)
        y_train = torch.Tensor(y_train).type(torch.float32).unsqueeze(1)
        X_test = torch.Tensor(X_test).type(torch.float32)
        y_test = torch.Tensor(y_test).type(torch.float32).unsqueeze(1)
    else:
        # GTSRB 以及其它默认：直接转 Tensor，不改变形状
        # GTSRB 的 X 形状为 (N, 3, 32, 32)
        X_train = torch.Tensor(X_train).type(torch.float32)
        y_train = torch.Tensor(y_train).type(torch.int64)
        X_test = torch.Tensor(X_test).type(torch.float32)
        y_test = torch.Tensor(y_test).type(torch.int64)
    train_data = [(x, y) for x, y in zip(X_train, y_train)]
    test_data = [(x, y) for x, y in zip(X_test, y_test)]
    return id, train_data, test_data


class Metrics(object):
    def __init__(self, clients, params):
        self.params = params
        num_rounds = params['num_rounds']
        self.bytes_written = {c.id: [0] * num_rounds for c in clients}
        self.client_computations = {c.id: [0] * num_rounds for c in clients}
        self.bytes_read = {c.id: [0] * num_rounds for c in clients}
        self.accuracies = []
        self.train_accuracies = []

    def update(self, rnd, cid, stats):
        bytes_w, comp, bytes_r = stats
        self.bytes_written[cid][rnd] += bytes_w
        self.client_computations[cid][rnd] += comp
        self.bytes_read[cid][rnd] += bytes_r

    def write(self):
        metrics = {}
        metrics['dataset'] = self.params['dataset']
        metrics['num_rounds'] = self.params['num_rounds']
        metrics['eval_every'] = self.params['eval_every']
        metrics['learning_rate'] = self.params['learning_rate']
        metrics['mu'] = self.params['mu']
        metrics['num_epochs'] = self.params['num_epochs']
        metrics['batch_size'] = self.params['batch_size']
        metrics['accuracies'] = self.accuracies
        metrics['train_accuracies'] = self.train_accuracies
        metrics['client_computations'] = self.client_computations
        metrics['bytes_written'] = self.bytes_written
        metrics['bytes_read'] = self.bytes_read
        metrics_dir = os.path.join('out', self.params['dataset'], 'metrics_{}_{}_{}_{}_{}.json'.format(
            self.params['seed'], self.params['optimizer'], self.params['learning_rate'], self.params['num_epochs'],
            self.params['mu']))
        # os.mkdir(os.path.join('out', self.params['dataset']))
        if not os.path.exists('out'):
            os.mkdir('out')
        if not os.path.exists(os.path.join('out', self.params['dataset'])):
            os.mkdir(os.path.join('out', self.params['dataset']))
        with open(metrics_dir, 'w') as ouf:
            json.dump(metrics, ouf)

#!/usr/bin/env python3
"""MNIST实验快速版（原始test.py的函数，精简epoch）"""
import numpy as np, tensorflow as tf, os, gzip
from keras import losses
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')
np.random.seed(42)
tf.random.set_seed(42)

# ========== 数据加载（同test.py） ==========
DATA_DIR = './mnist_dataset'
def read_mnist_images(filename):
    with gzip.open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')
        buf = f.read()
        data = np.frombuffer(buf, dtype=np.uint8)
        data = data.reshape(num_images, rows * cols).astype(np.float32) / 255.0
        return data
def read_mnist_labels(filename):
    with gzip.open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        buf = f.read()
        data = np.frombuffer(buf, dtype=np.uint8)
        one_hot = np.zeros((num_labels, 10), dtype=np.float32)
        one_hot[np.arange(num_labels), data] = 1.0
        return one_hot

x_train = read_mnist_images(f'{DATA_DIR}/train-images-idx3-ubyte.gz')
y_train = read_mnist_labels(f'{DATA_DIR}/train-labels-idx1-ubyte.gz')
x_test = read_mnist_images(f'{DATA_DIR}/t10k-images-idx3-ubyte.gz')
y_test = read_mnist_labels(f'{DATA_DIR}/t10k-labels-idx1-ubyte.gz')
total_images = np.concatenate([x_train, x_test], axis=0)[:55000]
total_labels = np.concatenate([y_train, y_test], axis=0)[:55000]
origin_images_train = total_images[:50000]
origin_labels_train = total_labels[:50000]
origin_images_test = total_images[50000:]
origin_labels_test = total_labels[50000:]
print(f"数据加载完成: 训练集{len(origin_images_train)}, 测试集{len(origin_images_test)}")

def shuffer_images_and_labels(images, labels):
    shuffle_indices = np.random.permutation(np.arange(len(images)))
    return images[shuffle_indices], labels[shuffle_indices]
def batch_iter(images, labels, batch_size, epoch_num, shuffle=True):
    data_size = len(images)
    num_batches_per_epoch = int(data_size / batch_size)
    for epoch in range(epoch_num):
        if shuffle:
            shuffle_indices = np.random.permutation(np.arange(data_size))
            shuffled_data_feature = images[shuffle_indices]
            shuffled_data_label = labels[shuffle_indices]
        else:
            shuffled_data_feature = images
            shuffled_data_label = labels
        for batch_num in range(num_batches_per_epoch):
            start_index = batch_num * batch_size
            end_index = min((batch_num + 1) * batch_size, data_size)
            yield (shuffled_data_feature[start_index:end_index],
                   shuffled_data_label[start_index:end_index])

def build_model(hidden_layers=2, hidden_units=128, learning_rate=0.001):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=(784,), name='input'))
    for i in range(hidden_layers):
        model.add(tf.keras.layers.Dense(hidden_units, activation='relu', name=f'hidden_{i+1}'))
    model.add(tf.keras.layers.Dense(10, activation='softmax', name='output'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=losses.CategoricalCrossentropy(), metrics=['accuracy'])
    return model

def train_and_test(images_train, labels_train,
                   images_test, labels_test,
                   images_validation, labels_validation,
                   hidden_layers=2, hidden_units=128,
                   batch_size=128, epoch_num=10,
                   learning_rate=0.001, test_period=50, quiet=False):
    model = build_model(hidden_layers, hidden_units, learning_rate)
    if not quiet:
        print(f"训练: {hidden_layers}层×{hidden_units}节点, bs={batch_size}, epoch={epoch_num}, lr={learning_rate}")
    step = 0
    for batch_images, batch_labels in batch_iter(images_train, labels_train,
                                                  batch_size, epoch_num, shuffle=True):
        loss = model.train_on_batch(batch_images, batch_labels)
        step += 1
        if step % test_period == 0:
            test_loss, test_acc = model.evaluate(images_test, labels_test, verbose=0)
            if not quiet:
                print(f"  第{step:4d}步 | 准确率: {test_acc:.4f}")
    val_loss, val_acc = model.evaluate(images_validation, labels_validation, verbose=0)
    if not quiet:
        print(f"  >> 最终验证准确率: {val_acc:.4f}\n")
    return val_acc

def stratified_split(images, labels, train_ratio):
    num_classes = 10
    train_imgs_list, train_lbls_list, test_imgs_list, test_lbls_list = [], [], [], []
    for c in range(num_classes):
        class_indices = np.where(np.argmax(labels, axis=1) == c)[0]
        np.random.shuffle(class_indices)
        split_idx = int(len(class_indices) * train_ratio)
        train_imgs_list.append(images[class_indices[:split_idx]])
        train_lbls_list.append(labels[class_indices[:split_idx]])
        test_imgs_list.append(images[class_indices[split_idx:]])
        test_lbls_list.append(labels[class_indices[split_idx:]])
    train_images = np.concatenate(train_imgs_list, axis=0)
    train_labels = np.concatenate(train_lbls_list, axis=0)
    test_images = np.concatenate(test_imgs_list, axis=0)
    test_labels = np.concatenate(test_lbls_list, axis=0)
    train_images, train_labels = shuffer_images_and_labels(train_images, train_labels)
    test_images, test_labels = shuffer_images_and_labels(test_images, test_labels)
    return train_images, train_labels, test_images, test_labels

def stratified_kfold_indices(labels, k):
    num_classes = 10
    folds = [[] for _ in range(k)]
    for c in range(num_classes):
        class_indices = np.where(np.argmax(labels, axis=1) == c)[0]
        np.random.shuffle(class_indices)
        for i, idx in enumerate(class_indices):
            folds[i % k].append(idx)
    result = []
    for i in range(k):
        test_idx = np.array(folds[i])
        train_idx = np.concatenate([np.array(folds[j]) for j in range(k) if j != i])
        result.append((train_idx, test_idx))
    return result

# ========== 实验 ==========

EPOCHS = 8  # 快速版统一用8个epoch

# 实验1: 基线
print("\n" + "="*55)
print("实验1: 基线模型")
print("="*55)
acc_base = train_and_test(origin_images_train, origin_labels_train,
                          origin_images_test, origin_labels_test,
                          origin_images_test, origin_labels_test,
                          hidden_layers=2, hidden_units=128,
                          batch_size=128, epoch_num=EPOCHS,
                          learning_rate=0.001, test_period=50)
print(f"基线准确率: {acc_base:.4f}")

# 实验2: 调参
print("\n" + "="*55)
print("实验2: 调参达到97%+")
print("="*55)
best_acc = 0
for hl, hu, bs, ep, lr in [(2,128,128,10,0.001), (2,256,128,8,0.001), (3,256,64,10,0.001)]:
    acc = train_and_test(origin_images_train, origin_labels_train,
                         origin_images_test, origin_labels_test,
                         origin_images_test, origin_labels_test,
                         hidden_layers=hl, hidden_units=hu,
                         batch_size=bs, epoch_num=ep,
                         learning_rate=lr, test_period=50)
    if acc > best_acc: best_acc = acc
    if best_acc >= 0.97:
        print(f"✅ 达标! ({hl},{hu},{bs},{ep},{lr}): {acc:.4f}")
        break
print(f"最佳调参准确率: {best_acc:.4f}")

# 实验3: 留出法
print("\n" + "="*55)
print("实验3: 留出法（不同比例）")
print("="*55)
ho_results = []
for ratio in [0.5, 0.7, 0.9]:
    accs = []
    for _ in range(3):
        tr_i, tr_l, te_i, te_l = stratified_split(total_images, total_labels, ratio)
        a = train_and_test(tr_i, tr_l, te_i, te_l, te_i, te_l,
                          hidden_layers=2, hidden_units=128,
                          batch_size=128, epoch_num=EPOCHS,
                          learning_rate=0.001, test_period=50, quiet=True)
        accs.append(a)
    m = np.mean(accs)
    ho_results.append((ratio, m, accs))
    print(f"  训练集{ratio*100:.0f}%: 准确率={m:.4f} (3次: {[f'{x:.4f}' for x in accs]})")

# 实验4: k折交叉验证
print("\n" + "="*55)
print("实验4: k折交叉验证")
print("="*55)
cv_results = []
for k in [3, 5, 10]:
    folds = stratified_kfold_indices(total_labels, k)
    accs = []
    for tr_idx, te_idx in folds:
        a = train_and_test(total_images[tr_idx], total_labels[tr_idx],
                          total_images[te_idx], total_labels[te_idx],
                          total_images[te_idx], total_labels[te_idx],
                          hidden_layers=2, hidden_units=128,
                          batch_size=128, epoch_num=EPOCHS,
                          learning_rate=0.001, test_period=50, quiet=True)
        accs.append(a)
    m, s = np.mean(accs), np.std(accs)
    cv_results.append((k, accs, m, s))
    print(f"  k={k}: 各折={[f'{x:.4f}' for x in accs]} -> {m:.4f}±{s:.4f}")

# 实验5: 模型参数
print("\n" + "="*55)
print("实验5: 不同模型参数的影响")
print("="*55)
m_results = []
for hl, hu in [(1,64),(1,128),(1,256),(2,64),(2,128),(2,256),(3,64),(3,128)]:
    a = train_and_test(origin_images_train, origin_labels_train,
                      origin_images_test, origin_labels_test,
                      origin_images_test, origin_labels_test,
                      hidden_layers=hl, hidden_units=hu,
                      batch_size=128, epoch_num=EPOCHS,
                      learning_rate=0.001, test_period=50)
    m_results.append((hl, hu, a))

# 实验6: 训练参数
print("\n" + "="*55)
print("实验6: 不同训练参数的影响")
print("="*55)
t_results = []
for bs, ep, lr in [(64,8,0.001),(128,8,0.001),(256,8,0.001),
                   (128,5,0.001),(128,10,0.001),(128,8,0.01),(128,8,0.0001)]:
    a = train_and_test(origin_images_train, origin_labels_train,
                      origin_images_test, origin_labels_test,
                      origin_images_test, origin_labels_test,
                      hidden_layers=2, hidden_units=128,
                      batch_size=bs, epoch_num=ep,
                      learning_rate=lr, test_period=50)
    t_results.append((bs, ep, lr, a))

# ========== 汇总 ==========
print("\n\n" + "="*65)
print("📊  实验结果汇总")
print("="*65)
print(f"\n实验1 - 基线模型: {acc_base:.4f}")
print(f"实验2 - 调参最佳: {best_acc:.4f}")
print(f"\n实验3 - 留出法:")
for r,m,a in ho_results:
    print(f"  训练集{r*100:.0f}%: 平均准确率={m:.4f}")
print(f"\n实验4 - k折交叉验证:")
for k,ac,m,s in cv_results:
    print(f"  k={k}: {m:.4f}±{s:.4f}")
print(f"\n实验5 - 模型参数影响:")
for hl,hu,a in m_results:
    print(f"  隐藏层={hl}, 节点数={hu}: {a:.4f}")
print(f"\n实验6 - 训练参数影响:")
for bs,ep,lr,a in t_results:
    print(f"  batch_size={bs}, epoch={ep}, lr={lr}: {a:.4f}")
print("="*65)

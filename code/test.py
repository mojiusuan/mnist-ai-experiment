import numpy as np
import tensorflow as tf
import random
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

tf.get_logger().setLevel('ERROR')

# ============================================================
# 数据加载和预处理
# ============================================================

# ============================================================
# 使用本地MNIST gzip文件直接读取（避免网络下载）
# ============================================================

import gzip

def read_mnist_images(filename):
    """读取MNIST图片文件（idx3-ubyte格式），返回shape (N, 784)的numpy数组"""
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
    """读取MNIST标签文件（idx1-ubyte格式），返回one-hot编码数组"""
    with gzip.open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        buf = f.read()
        data = np.frombuffer(buf, dtype=np.uint8)
        one_hot = np.zeros((num_labels, 10), dtype=np.float32)
        one_hot[np.arange(num_labels), data] = 1.0
        return one_hot

# 本地数据集路径
DATA_DIR = './mnist_dataset'
train_images_path = f'{DATA_DIR}/train-images-idx3-ubyte.gz'
train_labels_path = f'{DATA_DIR}/train-labels-idx1-ubyte.gz'
test_images_path = f'{DATA_DIR}/t10k-images-idx3-ubyte.gz'
test_labels_path = f'{DATA_DIR}/t10k-labels-idx1-ubyte.gz'

x_train = read_mnist_images(train_images_path)
y_train = read_mnist_labels(train_labels_path)
x_test = read_mnist_images(test_images_path)
y_test = read_mnist_labels(test_labels_path)

# 合并全部数据（60000训练 + 10000测试 = 70000），取前55000个样本（与原实验一致）
total_images = np.concatenate([x_train, x_test], axis=0)
total_labels = np.concatenate([y_train, y_test], axis=0)
total_images, total_labels = total_images[:55000], total_labels[:55000]

# 简单划分前50000个为训练集，后5000个为测试集
origin_images_train = total_images[:50000]
origin_labels_train = total_labels[:50000]
origin_images_test = total_images[50000:]
origin_labels_test = total_labels[50000:]


# ============================================================
# 工具函数
# ============================================================

# 将 numpy 数组中的图片和标签顺序打乱
def shuffer_images_and_labels(images, labels):
    shuffle_indices = np.random.permutation(np.arange(len(images)))
    shuffled_images = images[shuffle_indices]
    shuffled_labels = labels[shuffle_indices]
    return shuffled_images, shuffled_labels

# 将label从长度10的one hot向量转换为0~9的数字
def get_label(label):
    return np.argmax(label)

# 批次迭代器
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


# ============================================================
# 模型构建函数
# ============================================================

def build_model(hidden_layers=2, hidden_units=128, learning_rate=0.001):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=(784,), name='input'))
    for i in range(hidden_layers):
        model.add(tf.keras.layers.Dense(hidden_units, activation='relu',
                                        name=f'hidden_{i+1}'))
    model.add(tf.keras.layers.Dense(10, activation='softmax', name='output'))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ============================================================
# 分层采样
# ============================================================

def stratified_split(images, labels, train_ratio):
    """
    分层采样：将数据按标签（0~9）分层，每层内部按 train_ratio 比例划分。
    返回: (train_images, train_labels, test_images, test_labels)
    """
    num_classes = 10
    train_imgs_list = []
    train_lbls_list = []
    test_imgs_list = []
    test_lbls_list = []

    for c in range(num_classes):
        # 找到属于该类的样本索引
        class_indices = np.where(np.argmax(labels, axis=1) == c)[0]
        np.random.shuffle(class_indices)

        split_idx = int(len(class_indices) * train_ratio)
        train_idx = class_indices[:split_idx]
        test_idx = class_indices[split_idx:]

        train_imgs_list.append(images[train_idx])
        train_lbls_list.append(labels[train_idx])
        test_imgs_list.append(images[test_idx])
        test_lbls_list.append(labels[test_idx])

    train_images = np.concatenate(train_imgs_list, axis=0)
    train_labels = np.concatenate(train_lbls_list, axis=0)
    test_images = np.concatenate(test_imgs_list, axis=0)
    test_labels = np.concatenate(test_lbls_list, axis=0)

    # 打乱训练集
    train_images, train_labels = shuffer_images_and_labels(train_images, train_labels)
    test_images, test_labels = shuffer_images_and_labels(test_images, test_labels)

    return train_images, train_labels, test_images, test_labels


def stratified_kfold_indices(labels, k):
    """
    生成分层k折交叉验证的索引。
    返回: list of (train_indices, test_indices) for each fold
    """
    num_classes = 10
    n = len(labels)
    all_indices = np.arange(n)

    folds = [[] for _ in range(k)]

    # 对每个类别，分成k份
    for c in range(num_classes):
        class_indices = np.where(np.argmax(labels, axis=1) == c)[0]
        np.random.shuffle(class_indices)
        # 尽量均匀分配到各个fold
        for i, idx in enumerate(class_indices):
            fold_id = i % k
            folds[fold_id].append(idx)

    result = []
    for i in range(k):
        test_idx = np.array(folds[i])
        train_idx = np.concatenate([np.array(folds[j]) for j in range(k) if j != i])
        result.append((train_idx, test_idx))

    return result


# ============================================================
# 核心函数1：train_and_test — 构建和训练模型
# ============================================================

def train_and_test(images_train, labels_train,
                   images_test, labels_test,
                   images_validation, labels_validation,
                   hidden_layers=2, hidden_units=128,
                   batch_size=128, epoch_num=20,
                   learning_rate=0.001, test_period=50):
    """
    构建多层神经网络模型，训练并在测试集上周期性测试，
    训练完成后在验证集上评估，返回验证准确率。
    """
    model = build_model(hidden_layers, hidden_units, learning_rate)

    print(f"\n{'='*60}")
    print(f"训练参数: 隐藏层={hidden_layers}, 隐藏层节点={hidden_units}, "
          f"batch_size={batch_size}, epoch_num={epoch_num}, lr={learning_rate}")
    print(f"训练样本数: {len(images_train)}, 测试样本数: {len(images_test)}")
    print(f"{'='*60}")

    step = 0
    for batch_images, batch_labels in batch_iter(images_train, labels_train,
                                                  batch_size, epoch_num,
                                                  shuffle=True):
        loss = model.train_on_batch(batch_images, batch_labels)
        step += 1
        if step % test_period == 0:
            test_loss, test_acc = model.evaluate(images_test, labels_test,
                                                  verbose=0)
            print(f"  第 {step:4d} step | 测试集准确率: {test_acc:.4f} | loss: {test_loss:.4f}")

    # 最终验证
    val_loss, val_acc = model.evaluate(images_validation, labels_validation,
                                        verbose=0)
    print(f"\n>> 最终验证集准确率: {val_acc:.4f} | loss: {val_loss:.4f}\n")
    return val_acc


# ============================================================
# 核心函数2：hold_out — 留出法
# ============================================================

def hold_out(images, labels, train_percentage):
    """
    使用分层采样的留出法，按 train_percentage 比例划分训练/测试集，
    调用 train_and_test 训练并测试。
    参数:
        images: shape (N, 784)
        labels: shape (N, 10) one-hot
        train_percentage: 训练集比例 (如 0.8)
    返回: 测试准确率
    """
    train_imgs, train_lbls, test_imgs, test_lbls = stratified_split(
        images, labels, train_percentage
    )

    # 用测试集同时作为测试和验证（留出法评估）
    accuracy = train_and_test(
        train_imgs, train_lbls,
        test_imgs, test_lbls,
        test_imgs, test_lbls,
        hidden_layers=2, hidden_units=128,
        batch_size=128, epoch_num=10,
        learning_rate=0.001, test_period=50
    )
    return accuracy


# ============================================================
# 核心函数3：cross_validation — k折交叉验证
# ============================================================

def cross_validation(images, labels, k):
    """
    使用分层采样的k折交叉验证。
    参数:
        images: shape (N, 784)
        labels: shape (N, 10) one-hot
        k: 折数
    返回: k次验证准确率的列表
    """
    fold_indices = stratified_kfold_indices(labels, k)
    accuracies = []

    print(f"\n{'#'*60}")
    print(f"开始 {k}-折交叉验证")
    print(f"{'#'*60}")

    for fold_idx, (train_idx, test_idx) in enumerate(fold_indices):
        print(f"\n--- 第 {fold_idx+1}/{k} 折 ---")
        train_imgs = images[train_idx]
        train_lbls = labels[train_idx]
        test_imgs = images[test_idx]
        test_lbls = labels[test_idx]

        acc = train_and_test(
            train_imgs, train_lbls,
            test_imgs, test_lbls,
            test_imgs, test_lbls,
            hidden_layers=2, hidden_units=128,
            batch_size=128, epoch_num=15,
            learning_rate=0.001, test_period=30
        )
        accuracies.append(acc)

    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    print(f"\n{'#'*60}")
    print(f"{k}-折交叉验证结果: 各折准确率 = {accuracies}")
    print(f"平均准确率 = {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'#'*60}\n")

    return accuracies


# ============================================================
# 实验2：调参使准确率达到97%以上
# ============================================================

def experiment_tune_params():
    """调整模型参数使准确率达到97%以上"""
    print("\n" + "="*70)
    print("实验2: 调参 — 使用 origin_*_train/test 使准确率 > 97%")
    print("="*70)

    best_acc = 0
    # 尝试不同的配置，找到能达到97%以上的参数
    configs = [
        # (hidden_layers, hidden_units, batch_size, epoch_num, lr)
        (2, 128, 128, 20, 0.001),
        (2, 256, 128, 15, 0.001),
        (3, 128, 64, 20, 0.001),
        (3, 256, 64, 15, 0.001),
    ]

    for cfg in configs:
        hl, hu, bs, ep, lr = cfg
        acc = train_and_test(
            origin_images_train, origin_labels_train,
            origin_images_test, origin_labels_test,
            origin_images_test, origin_labels_test,
            hidden_layers=hl, hidden_units=hu,
            batch_size=bs, epoch_num=ep,
            learning_rate=lr, test_period=50
        )
        if acc > best_acc:
            best_acc = acc
        if best_acc >= 0.97:
            print(f"\n✅ 已达到 97% 以上! 最佳配置: {cfg}, 准确率 = {best_acc:.4f}")
            break

    print(f"\n最佳测试准确率: {best_acc:.4f}")
    return best_acc


# ============================================================
# 实验3：留出法 — 不同划分比例的影响
# ============================================================

def experiment_hold_out():
    """使用留出法，测试3种不同比例下的准确率"""
    print("\n" + "="*70)
    print("实验3: 留出法 — 不同划分比例的影响")
    print("="*70)

    ratios = [0.5, 0.7, 0.9]
    results = []

    for ratio in ratios:
        print(f"\n>>> 训练集比例: {ratio*100:.0f}%")
        # 重复3次取平均
        accs = []
        for repeat in range(3):
            acc = hold_out(total_images, total_labels, ratio)
            accs.append(acc)
        mean_acc = np.mean(accs)
        results.append((ratio, mean_acc, accs))
        print(f"   训练比例 {ratio*100:.0f}%: 平均准确率 = {mean_acc:.4f} "
              f"(各次: {[f'{a:.4f}' for a in accs]})")

    print(f"\n{'='*70}")
    print("留出法结果汇总:")
    for ratio, mean_acc, accs in results:
        print(f"  训练集 {ratio*100:.0f}%: 平均准确率 = {mean_acc:.4f}")
    print(f"{'='*70}\n")

    return results


# ============================================================
# 实验4：k折交叉验证 — 不同k值的影响
# ============================================================

def experiment_cross_validation():
    """使用k折交叉验证，测试3种不同k值下的准确率"""
    print("\n" + "="*70)
    print("实验4: k折交叉验证 — 不同k值的影响")
    print("="*70)

    k_values = [3, 5, 10]
    results = []

    for k in k_values:
        accs = cross_validation(total_images, total_labels, k)
        results.append((k, accs))

    print(f"\n{'='*70}")
    print("k折交叉验证结果汇总:")
    for k, accs in results:
        print(f"  k={k}: 各折={[f'{a:.4f}' for a in accs]}, "
              f"平均={np.mean(accs):.4f}, 标准差={np.std(accs):.4f}")
    print(f"{'='*70}\n")

    return results


# ============================================================
# 实验5：不同模型参数对准确率的影响
# ============================================================

def experiment_model_params():
    """测试不同隐藏层数和隐藏层节点数对准确率的影响"""
    print("\n" + "="*70)
    print("实验5: 不同模型参数对准确率的影响")
    print("="*70)

    configs = [
        (1, 64), (1, 128), (1, 256),
        (2, 64), (2, 128), (2, 256),
        (3, 64), (3, 128),
    ]

    results = []
    for hl, hu in configs:
        acc = train_and_test(
            origin_images_train, origin_labels_train,
            origin_images_test, origin_labels_test,
            origin_images_test, origin_labels_test,
            hidden_layers=hl, hidden_units=hu,
            batch_size=128, epoch_num=15,
            learning_rate=0.001, test_period=50
        )
        results.append((hl, hu, acc))

    print(f"\n{'='*70}")
    print("模型参数影响汇总:")
    for hl, hu, acc in results:
        print(f"  隐藏层={hl}, 节点={hu}: 准确率 = {acc:.4f}")
    print(f"{'='*70}\n")

    return results


# ============================================================
# 实验6：不同训练参数对准确率的影响
# ============================================================

def experiment_training_params():
    """测试不同batch_size, epoch_num, 学习率对准确率的影响"""
    print("\n" + "="*70)
    print("实验6: 不同训练参数对准确率的影响")
    print("="*70)

    configs = [
        # (batch_size, epoch_num, lr)
        (64,  15, 0.001),
        (128, 15, 0.001),
        (256, 15, 0.001),
        (128, 10, 0.001),
        (128, 20, 0.001),
        (128, 15, 0.01),
        (128, 15, 0.0001),
    ]

    results = []
    for bs, ep, lr in configs:
        acc = train_and_test(
            origin_images_train, origin_labels_train,
            origin_images_test, origin_labels_test,
            origin_images_test, origin_labels_test,
            hidden_layers=2, hidden_units=128,
            batch_size=bs, epoch_num=ep,
            learning_rate=lr, test_period=50
        )
        results.append((bs, ep, lr, acc))

    print(f"\n{'='*70}")
    print("训练参数影响汇总:")
    for bs, ep, lr, acc in results:
        print(f"  batch_size={bs}, epoch={ep}, lr={lr}: 准确率 = {acc:.4f}")
    print(f"{'='*70}\n")

    return results


# ============================================================
# 主函数：运行所有实验
# ============================================================

if __name__ == '__main__':
    np.random.seed(42)
    tf.random.set_seed(42)

    print("="*70)
    print("基于神经网络的 MNIST 手写数字识别 — 实验报告")
    print("="*70)

    # 实验1：使用简单划分训练测试（基础验证）
    print("\n" + "="*70)
    print("实验1: 基础模型 — 使用 origin_*_train/test")
    print("="*70)
    acc_baseline = train_and_test(
        origin_images_train, origin_labels_train,
        origin_images_test, origin_labels_test,
        origin_images_test, origin_labels_test,
        hidden_layers=2, hidden_units=128,
        batch_size=128, epoch_num=20,
        learning_rate=0.001, test_period=50
    )
    print(f"基线准确率: {acc_baseline:.4f}")

    # 实验2：调参达到97%以上
    exp2_result = experiment_tune_params()

    # 实验5：不同模型参数的影响
    print(f"\n{'#'*70}")
    print("实验5: 不同模型参数的影响（隐藏层数、节点数）")
    print(f"{'#'*70}")
    exp5_results = experiment_model_params()

    # 实验6：不同训练参数的影响
    print(f"\n{'#'*70}")
    print("实验6: 不同训练参数的影响（batch_size, epoch, lr）")
    print(f"{'#'*70}")
    exp6_results = experiment_training_params()

    # 实验3：留出法 — 不同比例
    exp3_results = experiment_hold_out()

    # 实验4：k折交叉验证 — 不同k值
    exp4_results = experiment_cross_validation()

    # ========== 最终总结 ==========
    print("\n\n")
    print("="*70)
    print("最终实验结果汇总")
    print("="*70)

    print(f"\n【实验1】基线模型准确率: {acc_baseline:.4f}")

    print(f"\n【实验2】调参达到97%以上: 最佳准确率 = {exp2_result:.4f}")

    print(f"\n【实验3】留出法不同比例:")
    for ratio, mean_acc, accs in exp3_results:
        print(f"  训练集比例 {ratio*100:.0f}%: 平均准确率 = {mean_acc:.4f}")

    print(f"\n【实验4】k折交叉验证:")
    for k, accs in exp4_results:
        print(f"  k={k}: 平均准确率 = {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    print(f"\n【实验5】不同模型参数:")
    for hl, hu, acc in exp5_results:
        print(f"  隐藏层={hl}, 节点={hu}: 准确率 = {acc:.4f}")

    print(f"\n【实验6】不同训练参数:")
    for bs, ep, lr, acc in exp6_results:
        print(f"  batch_size={bs}, epoch={ep}, lr={lr}: 准确率 = {acc:.4f}")

    print(f"\n{'='*70}")
    print("实验完成！")
    print(f"{'='*70}")

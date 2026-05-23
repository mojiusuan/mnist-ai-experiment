# 🧠 基于神经网络的 MNIST 手写数字识别

《人工智能》课程实验 — 网络与信息安全学院

## 📋 实验内容

使用 MNIST 手写数字数据集，构建多层神经网络模型，实现手写数字识别，并通过不同评估方法分析模型性能：

1. **基础模型构建与训练** — 使用简单划分训练/测试集，使准确率达到 97%+
2. **留出法（Hold-out）** — 分层采样，比较不同划分比例的影响
3. **k 折交叉验证** — 分层采样，比较不同 k 值的影响
4. **模型参数分析** — 隐藏层数、节点数对准确率的影响
5. **训练参数分析** — batch size、epoch、学习率对准确率的影响

## 🔧 环境配置

### 方式一：使用 pip（推荐）

```bash
# 创建虚拟环境（可选）
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install tensorflow numpy
```

### 方式二：使用 Anaconda

```bash
conda create -n mnist-exp python=3.9
conda activate mnist-exp
conda install tensorflow numpy
```

### 验证环境

```bash
cd code
python tensorflow_test.py
# 预期输出: Hello Tensorflow!
```

## 🚀 快速开始

```bash
cd code

# 方式一：跑快速版（epoch 较少，验证功能）
python run_fast.py

# 方式二：跑完整实验（含所有调参、对比实验）
python test.py
```

### 代码结构

| 文件 | 说明 |
|------|------|
| `test.py` | 完整实验代码（所有函数 + 实验结果输出） |
| `run_fast.py` | 快速版（epoch 精简，适合先验证功能） |
| `tensorflow_test.py` | TensorFlow 环境测试脚本 |
| `mnist_dataset/` | MNIST 原始数据集（gzip 格式） |

### test.py 包含的函数

| 函数 | 说明 |
|------|------|
| `train_and_test()` | 构建多层网络并训练，周期性输出准确率 |
| `hold_out()` | 分层采样留出法 |
| `cross_validation()` | 分层采样 k 折交叉验证 |
| `stratified_split()` | 分层采样划分数据集 |
| `stratified_kfold_indices()` | 分层交叉验证索引生成 |
| `batch_iter()` | mini-batch 迭代器 |
| `experiment_tune_params()` | 调参使准确率达到 97% |
| `experiment_hold_out()` | 不同比例留出法对比 |
| `experiment_cross_validation()` | 不同 k 值交叉验证对比 |
| `experiment_model_params()` | 隐藏层结构影响分析 |
| `experiment_training_params()` | 训练超参数影响分析 |

## ⚠️ 注意事项

- **无 GPU 时使用 CPU 训练**：代码自动检测，CPU 训练较慢，epoch 数建议适当减少
- **数据集加载**：如果运行 `test.py` 时报网络错误，确保 MNIST 数据可下载或使用本地 `read_mnist_images/labels` 函数（已内置本地读取）

## 📄 实验报告模板

实验报告模板位于 `template/` 目录（docx 格式），需自行按实验结果填写。

---
marp: true
theme: default
paginate: true
size: 16:9
html: true
---
# 项目介绍
本项目用于课堂演示：
- 输入 8 维特征，输出 1 维污染物浓度。
- 可训练三种模型：RF、CNN、MLP。
- 可修改模型参数，探索不同参数下模型训练情况。

---
# 使用建议
<!-- _color: #d32f2f -->
- 建议使用 Windows 版本进行课堂任务；Mac 版教程未经测试。

---

# 回归模型课堂 Demo（零基础详细教程，基于 VS Code）

本项目用于课堂演示：
- 输入 8 维特征，输出 1 维污染物浓度。
- 可训练三种模型：RF、CNN、MLP。
- 可生成 8 通道图像并进行推理，输出不规则高/中/低浓度区域图。

下面分 Windows 和 Mac 两个版本，全部在 VS Code 中完成。

---

## A. VS Code 通用准备（两种系统都要做）

### A1. 安装 VS Code
1) 打开浏览器，访问 https://code.visualstudio.com/
2) 下载并安装 VS Code

---

### A2. 安装 VS Code 插件
打开 VS Code 左侧“扩展”图标（四个小方块），搜索并安装：
- Python (微软官方)
- GitHub Pull Requests and Issues（可选）

---

### A3. 从 GitHub 克隆项目
1) 在 VS Code 中按 `Ctrl+Shift+P`（Mac 是 `Cmd+Shift+P`）
2) 输入 `Git: Clone` 回车
3) 粘贴你的 GitHub 仓库地址
4) 选择一个本地保存位置
5) 克隆完成后点“打开"

---
## B. Windows 版本（零基础教学）

### B1. 安装 Python
1) 打开 https://www.python.org/downloads/ 
2) 选择对应的版本Windows或MacOS版本的Python install manager
3) 命令行安装时一路按“y”就行

---

### B2. 打开 VS Code 终端
1) 打开 VS Code
2) 菜单栏 -> 终端 -> 新建终端

### B3. 创建虚拟环境
在终端输入：

```powershell
python -m venv .venv
```
P.S. 如果出现无法加载文件，因为此系统禁止运行脚本等相关报错先在终端输入：
```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

---

### B4. 激活虚拟环境
在终端输入：

```powershell
.\.venv\Scripts\Activate.ps1
```

看到行首有 `(.venv)` 就表示成功。

---

### B5. 安装依赖
在终端输入：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
或
```
.\.venv\Scripts\python.exe -m pip install -r .\retrieval_model_train-main\requirements.txt
```

### B6. 生成训练数据（8 维输入）

```powershell
.\.venv\Scripts\python.exe scripts\generate_demo_csv.py
```

---

### B7. 训练模型

```powershell
.\.venv\Scripts\python.exe train_single.py --config configs\demo_mlp.yaml
.\.venv\Scripts\python.exe train_single.py --config configs\demo_cnn.yaml
.\.venv\Scripts\python.exe train_single.py --config configs\demo_rf.yaml
```

训练完成后会生成：
- 模型文件：`outputs/Single_*/*_best.joblib`
- 散点图（拟合线 + R2/RMSE）：`outputs/Single_*/image/*_scatter.png`
- 损失曲线图：`outputs/Single_*/image/*_loss.png`
- 汇总 CSV：`outputs/Single_*/<model>_<source>_summary.csv`

---


### B8. 参数解释

命令里可以改的参数：
- `--config`：配置文件路径，一般不用改，除非你想换模型配置文件。
- `--model`：模型类型，写 `MLP` / `CNN` / `RF`。
- `--fold`：第几折模型，训练时保存的是 `fold0` ~ `fold4`。
- `--size`：输出图像大小，默认 128，想要更大图可以改成 256。
- `--seed`：随机种子，默认 42；想生成不同图像可以改成其他数字。
- `--out`：输出目录，默认 `outputs/infer`，一般不用改。

---

## C. Mac 版本（零基础教学）

### C1. 安装 Python
1) 打开 https://www.python.org/downloads/ 
2) 下载 Python 3.11（Mac 版）并安装

### C2. 打开 VS Code 终端
1) 打开 VS Code
2) 菜单栏 -> Terminal -> New Terminal

---
### C3. 创建虚拟环境

```bash
python3 -m venv .venv
```

### C4. 激活虚拟环境

```bash
source .venv/bin/activate
```

看到行首有 `(.venv)` 就表示成功。

### C5. 安装依赖

```bash
python -m pip install -r requirements.txt
```
---

### C6. 生成训练数据

```bash
python scripts/generate_demo_csv.py
```

### C7. 训练模型

```bash
python train_single.py --config configs/demo_mlp.yaml
python train_single.py --config configs/demo_cnn.yaml
python train_single.py --config configs/demo_rf.yaml
```

---
## D. 修改优化器与损失函数

打开配置文件（例如 `configs/demo_mlp.yaml`）：

```yaml
training:
  loss: l1   # 可选 l1 或 l2

optimizer:
  type: adam # 可选 adam 或 sgd
  learning_rate: 0.001
```
---
## E. 修改模型参数

打开对应的配置文件（例如 `configs/demo_mlp.yaml`），可以调整以下参数：

### E1. MLP 参数
```yaml
model:
  type: MLP
  hidden_layers: [64, 64, 32]   # 每一层的神经元数量
```
说明：
- `[64, 64, 32]` 表示 3 层隐藏层，大小依次是 64、64、32。
- 数字越大模型越复杂，但训练会更慢。

---
### E2. CNN 参数
```yaml
model:
  type: CNN
  cnn:
    hidden_dim: 64       # 每层通道数
    num_layers: 4        # 卷积层数量
    kernel_size: 3       # 卷积核大小
    dilation_base: 2     # 空洞卷积膨胀率
```
说明：
- `num_layers` 越大，模型越深，训练更慢。
- `hidden_dim` 越大，表达能力更强，但速度更慢。

---
### E3. RF 参数
```yaml
model:
  type: RF
  rf:
    n_estimators: 300    # 树的数量
    max_depth: 12        # 树的最大深度
    random_state: 42
```
说明：
- `n_estimators` 越大，效果可能更好，但训练更慢。
- `max_depth` 越大，模型越复杂，可能过拟合。

---
## F. 常见问题（新手必看）

1) **提示找不到模块**
确认已激活虚拟环境，终端前缀有 `(.venv)`。

2) **训练太慢**
把配置里的 `epochs` 改小，比如 30。

3) **没有输出图片**
确认训练成功，输出在 `outputs/` 文件夹。

---
## E. 课堂任务

1) **完成三种机器学习模型的训练任务，对比不同模型的训练结果**
2) **更改每个模型的参数，探索不同参数下模型训练情况**
```yaml
cnn:
  hidden_dim: 64   # 可更改范围（32-96）
  num_layers: 4    # 可更改范围（2-5）
MLP:
  output_dim: 1
  hidden_layers: [64, 64, 32, 32]  #可更改每个模型层数例如[32，32]数列个数为模型层数，数字为神经元数量
rf:
  n_estimators: 300    #决策树数量（200-400）
  max_depth: 12        #决策树深度（5-20）
```

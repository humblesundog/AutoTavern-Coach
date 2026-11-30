# Google AI Pro (Colab L4) 18M 自模拟训练指南

## 为什么选 Colab L4？
Google AI Pro 每月自带约 **200 计算单元（CU）**，其中 **`L4`** 是 `TavernGym` 自模拟训练的绝对甜点：
- **配置**：NVIDIA L4 (24GB VRAM, 原生 BF16) + **12 核 CPU** + **52GB 内存**
- **消耗**：~1.94 CU/小时（200 CU 可跑 **~100+ 小时/月**）
- **不要选 T4**：T4 只有 2 核 CPU，Rust 模拟器喂不饱 GPU。

## 一键打开 Colab Notebook（推荐）

直接点击下方链接在 Google Colab 打开已配置好的 Notebook（选择 **Runtime → Change runtime type → L4 GPU**）：

- https://colab.research.google.com/github/humblesundog/AutoTavern-Coach/blob/main/colab/AutoTavern_Colab_L4.ipynb

先运行 Cell 1–3 完成环境冒烟与 `.whl` 缓存；等新版本同步后，把 Cell 4 的 `RUN_FULL_18M` 改为 `True` 即可启动 18M 主力长训。

## 手动命令行运行步骤（新版本上线并同步模拟器后）

1. 在 Google Colab 新建 Notebook，菜单选择 **Runtime → Change runtime type → L4 GPU**；
2. 第一个 Cell 挂载 Google Drive 并克隆你的私有仓库：
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   !git clone https://github.com/<你的用户名>/AutoTavern-Coach.git /content/AutoTavern
   %cd /content/AutoTavern
   ```
3. 第二个 Cell 启动 18M 全参数 PFSP 自模拟训练（自动缓存 `.whl` 与断点续训）：
   ```bash
   !python colab/colab_train_l4.py \
       --drive-root /content/drive/MyDrive/AutoTavern \
       --preset colab_l4_18m \
       --run-name patch_new_18m \
       --iterations 500
   ```
4. **断连恢复**：Colab 会话断开或第二天继续训练时，直接重新执行上述两个 Cell：
   - `taverngym-*.whl` 直接从 Google Drive 2 秒装完（免重编 Rust）；
   - `--resume auto` 自动加载 `latest.pt` 无缝续训；
   - 训练完成后自动导出 `coach_18m.onnx`，下载回本地 RTX 4060 电脑放进教练工作台即可零显存 CPU 实时推理。

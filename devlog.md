# `ndp120-res-nn` 开发与问题回溯日志 (`devlog.md`)

---

## 2026-12-12 — 代码审计修复、延迟 QAT 工作流改造与 L4 QAT 算子提速

### 一、代码审计发现的问题与修复（Commit `c8fff60`）

#### 1. 语料打包污染与中文说话人切分失效（严重）
- **文件**：[res_nn/datasets_download.py](./res_nn/datasets_download.py)
- **问题**：
  - `slr28_rirs_noises` 在 `.pack.zip` 打包时将 `RIRS_NOISES/` 下约 60,000 个模拟/真实 RIR 冲激文件一并入包；`build_manifests()` 读 `.pack.zip` 时忽略了 `sub_dir`，仅用 `"noise" in name.lower()` 过滤，导致全部 RIR 冲激（路径均含 `rirs_noises`）混入噪声池（占比 ~98%），训练时被循环拼接为周期性脉冲噪声。
  - `thchs30` 的 `train/` 软链接与 `data/` 重复入包，且 `_speaker_key()` 仅按父目录分组，而 THCHS-30 文件平铺于 `data_thchs30/data/`（说话人 ID 在文件名前缀如 `A11_`），导致 `standard` 预设下 `val_manifest["speech_zh"]` 为空、`large` 预设下整库落入单组。
- **更新**：
  - 在 `CorpusSpec` 中新增 `pack_subdirs`，限制打包范围（`slr28_rirs_noises` 仅打 `RIRS_NOISES/pointsource_noises`，`thchs30` 仅打 `data_thchs30/data`，`aishell1` 仅打 `data_aishell/wav`，`musan` 仅打 `noise/speech/music`）；`_collect_audio_files()` 通过 `resolve()` 对软链接去重。
  - `_collect_from_pack_zip()` 与 `build_manifests()` 增加 `sub_dir` 路径前缀过滤（兼容已存在的旧 `.pack.zip`），并对 `farend_extra` 去重。
  - `_speaker_key()` 识别 THCHS-30 文件名前缀说话人 ID，实现严格按说话人切分 train/val。
- **影响**：若此前在 Google Drive 上用旧代码生成了分片（含大量 RIR 脉冲噪声），建议重新生成训练分片；已有 `.pack.zip` 可直接被修复后的 `build_manifests()` 正确过滤索引。

#### 2. 导出 C 头文件 `sk_nn_erb_pool_hi` 溢出与表缺失（严重）
- **文件**：[res_nn/export_c.py](./res_nn/export_c.py)
- **问题**：
  - Band 31 覆盖到 bin 255，左闭右开上界 `pool_hi[31] == 256`，但导出为 `uint8_t sk_nn_erb_pool_hi[32]`，在 C 中发生 `256 -> 0` 溢出。
  - 未导出 `ErbBandLayout.pool_w_q15` 三角池化权重；golden 向量 `g_erb[:, 2]`（$\gamma^2_{EX}$）采样区间为 `[-1536, 1536]` 而非 `[0, 256]`。
- **更新**：
  - 将 `sk_nn_erb_pool_lo` 与 `sk_nn_erb_pool_hi` 改为 `uint16_t`。
  - 导出 CSR 紧凑权重表 `sk_nn_erb_pool_w_off` 与 `sk_nn_erb_pool_w_q15`，并将 `g_erb[:, 2]` 采样范围修正为 `[0, 257)`。

#### 3. T4 `float16` AMP 下损失监控指标溢出 `NaN`（严重）
- **文件**：[res_nn/losses.py](./res_nn/losses.py)
- **问题**：`fp16` AMP 下 `g_act` 为 `float16`，`sp_den = torch.sum(sp_mask) * 254.0` 与 `torch.sum(sp_mask * g_act)` 在 `batch_size >= 16` 时超过 `65,504` 变为 `inf`，导致 `sp_ret` 与 `ns_supp_db` 变为 `NaN`。
- **更新**：`IntelligibilityLoss.forward()` 统一将输入与指标归约转为 `torch.float32` 计算。

#### 4. 合成器 VAD 固定绝对阈值误标低电平双讲语音（严重）
- **文件**：[res_nn/synthesizer.py](./res_nn/synthesizer.py)
- **问题**：`_compute_target_spec_and_vad()` 在全局随机缩放（`target_lvl` 低至 `-24 dBFS`）后使用固定绝对阈值 `-45 dBFS`，导致低 SER 双讲目标被标为 `vad = 0`；且帧能量仅用后 256 点，与 512 点加窗 STFT 错位半帧；2-mic `mic1` 增益失配未同步到 `target_ds`。
- **更新**：改用与 512 点 STFT 窗对齐的能量并按 `level_scale^2` 归一化消除全局电平影响；将 `mic1` 增益失配同步到 2-mic `target_ds`。

#### 5. 非 QAT Checkpoint 评估/导出尺度过期与模型配置还原（中高）
- **文件**：[res_nn/eval_wav.py](./res_nn/eval_wav.py)、[res_nn/train.py](./res_nn/train.py)
- **问题**：Phase 1 FP32 训练不更新 `w_q`，直接 `set_qat(True, freeze_scales=True)` 会冻结初始化随机 `w_q`；`eval_wav.py` 未从 checkpoint 读取 `model_cfg`。
- **更新**：从 checkpoint 还原 `ModelConfig`；对非 QAT checkpoint 先 `set_qat(True, freeze_scales=False)` 校准尺度再冻结导出。

#### 6. 分片索引脏数据、扩容与截断校验（中高）
- **文件**：[res_nn/preprocess.py](./res_nn/preprocess.py)、[res_nn/shard_codec.py](./res_nn/shard_codec.py)
- **问题**：`save_shard_index()` 合并旧条目导致 `pack_shards_to_tar()` 残留旧分片；`_populate_from_loose()` 中间分片大于首分片时越界；`is_valid_shard_file()` 未校验总字节长度；`sync_shards_to_local_ssd()` 缺少同目录短路。
- **更新**：`save_shard_index(..., replace=True)` 用于全量重建；修复 `_populate_from_loose()` 动态重分配扩容；`is_valid_shard_file()` 严格核对 `12 + hdr_len + compressed_bytes == file_size`；`sync_shards_to_local_ssd()` 增加同路径短路。

#### 7. DSP 前端低频泄漏与 TDC 状态连续性（中高）
- **文件**：[res_nn/dsp_frontend.py](./res_nn/dsp_frontend.py)
- **问题**：`E_sp` 清零 bin `0, 1, 256` 前已传入特征提取器，使 `<35 Hz` PDM 漂移泄漏至 `lf_q8[:, 0:2]`；TDC 锁定期间跳过 `_raw_far_stft` 更新导致失锁重搜首帧错位。
- **更新**：先清零 `E_sp_out`/`Y_sp_out` 的 bin `0, 1, 256` 再提取特征；持续更新 `_raw_far_stft`。

#### 8. 探测副作用与 Colab Notebook 清理（低）
- **文件**：[res_nn/hw_profile.py](./res_nn/hw_profile.py)、[res_nn/train.py](./res_nn/train.py)、[notebooks/02_colab_gpu_train_eval.ipynb](./notebooks/02_colab_gpu_train_eval.ipynb)
- **更新**：`probe_batch_and_vram()` 探测期间临时关闭单步编译并在 `finally` 中恢复所有 `scale_frozen`；移除 Notebook Cell 4 过时的源码正则热补丁和 `nvme_mmap` 硬编码覆盖。

---

### 二、延迟 QAT 与跳过 C 导出工作流（Commit `c8fff60`）

- **需求**：先只训练 FP32 并通过真实录音听测确认效果，满意后再单独执行 QAT；暂不生成 C 头文件。
- **更新**：
  - [res_nn/config.py](./res_nn/config.py) & [res_nn/train.py](./res_nn/train.py)：新增 `TrainConfig.export_c` / `--skip-c-export`；修复断点从已完成的 `fp32` 状态切换为 `--fp32-epochs 0 --qat-epochs N` 时原本会跳过 QAT 的逻辑，支持先 FP32 后独立 QAT。
  - [res_nn/hw_profile.py](./res_nn/hw_profile.py)：`probe_batch_and_vram(..., probe_qat=...)` 在 `qat_epochs == 0` 时跳过 QAT 显存探测。
  - [notebooks/02_colab_gpu_train_eval.ipynb](./notebooks/02_colab_gpu_train_eval.ipynb)：Cell 1 默认 `FP32_EPOCHS = 35, QAT_EPOCHS = 0, EXPORT_C = False, RESUME = True`；Cell 5 & 6 自动兼容 `best_int8_qat.pt` 或 `best_fp32.pt`。

---

### 三、L4 GPU QAT 训练提速优化（当前工作区修改）

- **现象（Colab L4 22 GB VRAM / 50 GB RAM / 230 GB SSD，150h 数据 `bs=512`）**：
  - `data_s = 33.2s`（仅占 2.7%），`step_s = 1137.9s`（~4.42 s/it，占 93.2%），`val` ~49.6s。
  - 根因：虽然 CUDAGraph 已捕获 250 步图，但禁用单步编译后每步发射大量未融合的 `int64` + `gather` + `.detach()` kernel，L4 显存带宽与 `int64` 吞吐受限；且 `eval()` 验证路径每轮都在跑 L4 上极慢（1/64 算力）的 `float64` 矩阵乘。
- **更新**：
  1. **新增全序列融合 QAT GRU 算子**（[res_nn/qat_kernels.py](./res_nn/qat_kernels.py)）：
     - CUDA 上提供 Triton 全序列融合前/反向内核（`_qat_gru_fwd_kernel` / `_qat_gru_bwd_kernel`），权重与隐状态常驻寄存器，把 250 步循环合并为单次 kernel 执行，并在首次调用时自动做前/反向数值自检，异常自动回退。
     - CPU 与回退路径通过 `_FastQatGruScanFn` + `lut_q15_from_q11_f32()`（`float32` + `int32 index_select`，与原 `int64` LUT 误差 `0.0`）消除 `int64`、`.gather()` 与冗余 `sigmoid`/`tanh` 节点。
  2. **训练/常规验证关闭 `float64`，导出保留精确 `int64/float64`**（[res_nn/quant.py](./res_nn/quant.py)、[res_nn/model.py](./res_nn/model.py)、[res_nn/train.py](./res_nn/train.py)）：
     - 新增 `exact_int` 控制位：训练与每轮 `val()` 走 `exact_int=False` 纯 `float32`（与精确模式误差 `<= 1 LSB`），仅在最终保存/导出/端到端评估与 parity 校验默认启用 `exact_int=True`（保持与 `PureIntResNNEmulator` `<= 2 LSB` 对齐）。
  3. **放宽 `nvme_mmap` 页缓存保底线**（[res_nn/preprocess.py](./res_nn/preprocess.py)）：
     - `MMAP_READ_MIN_FREE_RAM_BYTES` 从 `11 GiB` 降至 `6 GiB`，在 50 GB RAM 实例上多留 ~5 GB 热页缓存。

### 四、预处理 `StagePacks->val` 卡顿修复（当前工作区修改）

- **现象**：运行 [notebooks/01_colab_cpu_preprocess.ipynb](./notebooks/01_colab_cpu_preprocess.ipynb) Cell 5 时，`train` 分片已正常完成（`1125/1125`、`17.58 GB` `shards.tar`），但随后 `StagePacks->val: 0% 0/5` 长时间停滞。
- **根因**：
  - Cell 5 对 `train` 和 `val` 分别传了 `--stage-local /content/local_raw/train` 与 `/content/local_raw/val`，导致 `val` 阶段从 Google Drive FUSE **重新拷贝一遍**相同的几 GB `.pack.zip` 语料包（而 `shutil.copy2` 没有分块进度条，第一个大包拷完前 tqdm 一直显示 `0/5`）。
- **更新**：
  - [res_nn/preprocess.py](./res_nn/preprocess.py)：`stage_manifest_audio_to_local()` 优先从相邻 `/content/local_raw/*/packs` 硬链接/本地复用已缓存的 `.pack.zip`，并通过 `_copy_file_with_progress()` 原子临时文件 + 实时字节进度条替代阻塞的 `shutil.copy2`。
  - [notebooks/01_colab_cpu_preprocess.ipynb](./notebooks/01_colab_cpu_preprocess.ipynb)：Cell 5 统一传入共享目录 `--stage-local /content/local_raw`（`manifest_train.json` 与 `manifest_val.json` 天然分文件存放），`val` 阶段不再重复从 Drive 拷贝共享语料包。

---

### 五、Cell 4 误选空本地缓存目录导致 `train~0` 报错修复

- **现象**：在 [notebooks/02_colab_gpu_train_eval.ipynb](./notebooks/02_colab_gpu_train_eval.ipynb) Cell 4 启动训练时，打印 `[data] train~0 val~5440 clips` 并报 `FileNotFoundError: No shard_*.shd.zst, shard_*.npz, or shards.tar found in /content/local_shards/train`。
- **根因**：Cell 4 原先仅以 `(Path(LOCAL_SHARDS) / 'train').is_dir()` 判断是否使用本地目录。当本地缓存目录为空（如上一次镜像 `shards.tar` 中断只残留目录或 `.tmp` 文件）时，会误将空缓存目录当作 `--train-dir` 源目录，绕过 Drive 上真实的 `shards/train`。
- **更新**：
  - [notebooks/02_colab_gpu_train_eval.ipynb](./notebooks/02_colab_gpu_train_eval.ipynb)：移除与 `01_colab_cpu_preprocess.ipynb` 脱节的 `shards_packed`/`parts_manifest.json`/`.unpacked_manifest.json` 冗余逻辑；Cell 3 直接巡检 `{DRIVE_ROOT}/shards/{train,val}` 并复用 `res_nn.preprocess` 预热缓存，Cell 4 始终将 `{DRIVE_ROOT}/shards/{train,val}` 与 `--local-cache-dir /content/local_shards` 传给 `res_nn.train`。
  - [res_nn/preprocess.py](./res_nn/preprocess.py)：在 `_copy_file_with_progress` 中增加每 `256 MB` 一次 `fdatasync` + `posix_fadvise(POSIX_FADV_DONTNEED)` 驱逐 Linux Page Cache，避免拷贝大体积 `shards.tar` 导致容器 System RAM 膨胀。
  - [res_nn/train.py](./res_nn/train.py)：在进入 VRAM 探测前增加 `train_stats["num_clips"] <= 0` / `val_stats["num_clips"] <= 0` 的快速报错校验。

---

### 六、验证记录

- 使用 `/Users/czx/Hybrid_aec/.venv/bin/python` 运行 `tests/test_frontend_and_bands.py`、`tests/test_model_qat_and_export.py`、`tests/test_compression_and_autotune.py`：**29/29 单元测试通过**。
- `fast_gru_scan_qat` 前向误差 `0.0`，反向梯度余弦相似度 `> 0.999`；CPU 上 `sb_gru` 单算子前+反向实测提速 **2.0×**（`179.9 ms -> 90.1 ms`）；Triton CUDA 内核在 Colab L4 运行时首次自检后启用。
- `cc -fsyntax-only -Wall -Wextra -Werror` 验证导出 C 头文件无溢出与语法告警。
- 注：本地虚拟环境未安装 `pyroomacoustics`，`tests/test_synth_and_shards.py` 的完整 RIR 仿真测试需在安装该依赖（或 Colab）环境下执行；VAD 尺度不变性已通过轻量 mock 单独验证通过。

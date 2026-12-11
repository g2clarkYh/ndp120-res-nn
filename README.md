# NDP120 2-Mic Dual-Path RES-NN Training Suite (`res_nn_train`)

Self-contained pure-Python training, compressed preprocessing, hardware-auto GPU training, HiFi3 INT8/INT16 QAT, and C-weight export repository for the **NDP120 2-Mic AEC + BF + Neural Post-Filter** (`<= 80 MCPS`, `~50 KB` INT8 weights, telephony intelligibility first).

This directory has **zero imports outside `res_nn_train/`** and **zero proprietary Syntiant SDK files**, so it can be pushed directly to GitHub and cloned on Google Colab.

## Architecture Summary

- **Front-End & Geometry Decoupled Feature Interface (`res_nn/dsp_frontend.py`)**:
  - `UniversalResNNFeatureExtractor` depends **only** on the `16 kHz / 512 FFT / 256 hop (16 ms)` STFT grid — works with any linear front-end (1-mic or multi-mic, Kalman / NLMS / PBFDAF / RLS / external AEC / pure NS) and any mic spacing.
  - Scale-robust fixed-point `Q8` features (`32-ERB × 4` + `48-Bin LF × 3`): CMN-normalized residual `log2` power, scale-invariant echo-to-residual `log2` ratio, gain-invariant residual-to-far squared coherence $\gamma^2_{EX}$, and phase-aligned spatial coherence $\tilde{\eta}$ (neutral `0.5` / Q8 `128` for 1-mic / unknown arrays).
  - Training synthesis randomizes mic spacing across `35–120 mm` with 1-mic spatial dropout (`15%`) and AEC mismatch/bypass diversity (`15%`) so one set of `51 KB` INT8 weights generalizes across arrays and front-ends.
  - Default `DspFrontEnd` provides 1:1 NDP120 reference alignment (`80 Hz` RBJ HPF, `L = 6` `UnifiedKalman` linear AEC, PBFD-512 online TDC, linear `DS`).
- **Dual-Path Subband + Fullband GRU (`res_nn/model.py`, `51,008 B` INT8 weights, `~100K` MACs/frame)**:
  - **Pathway A (`32-ERB`)**: Shared `Linear(4->16)` + shared `GRU(16->16)` across 32 ERB bands + 4-group frequency projection (`64`-dim).
  - **Pathway B (`48-Bin < 1.5 kHz`)**: `Linear(144->24)` capturing `31.25 Hz` pitch-harmonic comb structure.
  - **Full-Band Core**: `GRU(88->64)` + skip-connected `32-ERB` envelope head + `48-Bin` fine harmonic mask head + `vad_head` driving a fidelity-first dynamic comfort floor (`-22 dB` speech / `-35 dB` pure echo & silence).
  - Vectorized projection layers + `@torch.jit.script` fused GRU recurrences for high GPU utilization.
- **HiFi3 Bit-Exact QAT & Pure-Integer Emulator (`res_nn/quant.py`, `res_nn/int_infer.py`, `res_nn/export_c.py`)**:
  - Power-of-2 shift `INT8` weights (`[-127, 127]`), `INT16` `Q11`/`Q15` activations & GRU states, `65`-entry piecewise-linear `Q15` `sigmoid`/`tanh` LUTs.
  - Pure-integer NumPy emulator matches PyTorch QAT within `<= 2 LSB` in Q15 and exports `sk_afe_res_nn_weights.h` with golden test vectors.

## End-to-End Data Compression & Hardware-Auto Training

- **Consolidated FLAC Corpus Packs (`res_nn/datasets_download.py`, `res_nn/audio_io.py`)**:
  - Downloads public corpora to fast scratch disk, transcodes to `16 kHz` mono 16-bit FLAC, and packs each corpus into a single `<corpus>.pack.zip` on Google Drive (saving ~40–65% space and avoiding Drive FUSE overhead on tens of thousands of loose files).
- **High-Density `.shd.zst` Feature Shards (`res_nn/shard_codec.py`, `res_nn/preprocess.py`)**:
  - Stores compressed magnitudes $|E|^{0.3}$ and $|S_{\text{early}}|^{0.3}$ on active bins `2..255` in `uint16 Q13`, bitpacks `vad`, applies lossless temporal delta + 16-bit byte-shuffle, and compresses with Zstandard (`level=6`, `zlib` fallback), cutting shard storage by `~2.5–3.5×` vs `.npz`.
- **Automatic Hardware Maximization & Max-Quality Recipe (`res_nn/hw_profile.py`, `res_nn/train.py`, `res_nn/model.py`)**:
  - Detects actual Colab/local GPU (`A100` / `L4` / `T4`), VRAM, CPU cores, RAM, and local SSD.
  - Auto-selects storage tier (`ram_preload` up to 75% on High-RAM A100/L4 — 150h fits 100% in A100 83 GB RAM → `local_ssd` on T4 → `stream`), auto-probes largest safe batch size (`--batch-size 0`), scales LR (`sqrt(bs/64)`) with warmup, and uses fused AdamW on CUDA.
  - **5–15× Faster Training**: Native cuDNN fused GRU (`torch._VF.gru`) + `TF32` + `bf16`/`fp16` AMP in Phase 1 (`FP32`), fast `float32` STE in Phase 2 (`QAT`) training with exact `float64`/`int64` `0 LSB` eval/export parity, plus multi-core parallel FLAC corpus packing.
  - **Higher Speech & AEC Quality (zero extra NDP120 MCPS)**: `ModelEMA` (`0.999`), hybrid asymmetric L1 + L2 + silence gain smoothness loss, on-GPU Q8 feature augmentation, and default `150h / large` (with `AISHELL-1`) `35 + 25` epoch recipe.

## Colab + Google Drive Workflow

1. Push `res_nn_train/` to your GitHub repository.
2. Open [notebooks/01_colab_cpu_preprocess.ipynb](notebooks/01_colab_cpu_preprocess.ipynb) on a **Colab CPU** runtime to download & FLAC-pack public bilingual corpora directly into Google Drive and generate resumable `.shd.zst` feature shards.
3. Open [notebooks/02_colab_gpu_train_eval.ipynb](notebooks/02_colab_gpu_train_eval.ipynb) on a **Colab GPU** runtime to run hardware-auto Phase 1 (`FP32`) -> Phase 2 (`INT8/INT16 QAT`), listen to inline A/B WAVs, and export `sk_afe_res_nn_weights.h` to Google Drive.

## Local Quick Verification

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run A/B inference on a real 2-mic + far WAV pair:

```bash
python -m res_nn.eval_wav --mic2ch path/to/rec_2mic.wav --far path/to/rec_far.wav --ckpt path/to/best_int8_qat.pt --out-dir eval_outputs
```

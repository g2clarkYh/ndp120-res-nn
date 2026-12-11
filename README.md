# NDP120 2-Mic Dual-Path RES-NN Training Suite (`res_nn_train`)

Self-contained pure-Python training, preprocessing, HiFi3 INT8/INT16 QAT, and C-weight export repository for the **NDP120 2-Mic AEC + BF + Neural Post-Filter** (`<= 80 MCPS`, `~50 KB` INT8 weights, telephony intelligibility first).

This directory has **zero imports outside `res_nn_train/`** and **zero proprietary Syntiant SDK files**, so it can be pushed directly to GitHub and cloned on Google Colab.

## Architecture Summary

- **Linear Distortionless Front-End (`res_nn/dsp_frontend.py`)**:
  - `16 kHz / 512 FFT / 256 hop (16 ms)` periodic $\sqrt{\text{Hann}}$ WOLA, `80 Hz` 2nd-order RBJ Butterworth HPF, `L = 6` 2-channel `UnifiedKalman` linear AEC, PBFD-512 online TDC, and `71 mm` broadside (`90°`) linear Delay-and-Sum (`DS`).
  - Scale-robust fixed-point `Q8` features (`32-ERB × 4` + `48-Bin LF × 3`): CMN-normalized residual `log2` power, scale-invariant echo-to-residual `log2` ratio, Kalman uncertainty-to-residual `log2` ratio, and 2-mic spatial coherence $\tilde{\eta}_{01}$.
- **Dual-Path Subband + Fullband GRU (`res_nn/model.py`, `51,008 B` INT8 weights, `~100K` MACs/frame)**:
  - **Pathway A (`32-ERB`)**: Shared `Linear(4->16)` + shared `GRU(16->16)` across 32 ERB bands + 4-group frequency projection (`64`-dim).
  - **Pathway B (`48-Bin < 1.5 kHz`)**: `Linear(144->24)` capturing `31.25 Hz` pitch-harmonic comb structure.
  - **Full-Band Core**: `GRU(88->64)` + skip-connected `32-ERB` envelope head + `48-Bin` fine harmonic mask head + `vad_head` driving a fidelity-first dynamic comfort floor (`-22 dB` speech / `-35 dB` pure echo & silence).
- **HiFi3 Bit-Exact QAT & Pure-Integer Emulator (`res_nn/quant.py`, `res_nn/int_infer.py`, `res_nn/export_c.py`)**:
  - Power-of-2 shift `INT8` weights (`[-127, 127]`), `INT16` `Q11`/`Q15` activations & GRU states, `65`-entry piecewise-linear `Q15` `sigmoid`/`tanh` LUTs.
  - Pure-integer NumPy emulator matches PyTorch QAT within `<= 2 LSB` in Q15 and exports `sk_afe_res_nn_weights.h` with golden test vectors.

## Colab + Google Drive Workflow

1. Push `res_nn_train/` to your GitHub repository.
2. Open [notebooks/01_colab_cpu_preprocess.ipynb](notebooks/01_colab_cpu_preprocess.ipynb) on a **Colab CPU** runtime to download public bilingual corpora (`THCHS-30`, optional `AISHELL-1`, `LibriSpeech`, `MUSAN`, `SLR28`, `AEC-Challenge`) directly into Google Drive and generate resumable `.npz` feature shards.
3. Open [notebooks/02_colab_gpu_train_eval.ipynb](notebooks/02_colab_gpu_train_eval.ipynb) on a **Colab GPU** runtime to run Phase 1 (`FP32`) -> Phase 2 (`INT8/INT16 QAT`), listen to inline A/B WAVs, and export `sk_afe_res_nn_weights.h` to Google Drive.

## Local Quick Verification

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run A/B inference on a real 2-mic + far WAV pair:

```bash
python -m res_nn.eval_wav --mic2ch path/to/rec_2mic.wav --far path/to/rec.far.wav --ckpt path/to/best_int8_qat.pt --out-dir eval_outputs
```

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import yaml
import traceback
import math
import numpy as np
import argparse
import glob
from pathlib import Path
from typing import Union, Dict
import soundfile as sf
import scipy.fft as _scipy_fft
from scipy.signal import resample_poly
import SILK2.Tools.logger as Logger
import sophon.sail as sail


class NumpyWavFrontend:
    """NumPy/SciPy mel filterbank frontend matching FunASR WavFrontendOnline.
    Avoids PyTorch entirely, eliminating pt_main_thread CPU overhead during bmodel inference.

    Pipeline: waveform -> log-mel fbank -> LFR -> CMVN
    """

    def __init__(self, fs=16000, n_mels=40, frame_length=25, frame_shift=10,
                 lfr_m=7, lfr_n=6, cmvn_file=None):
        self.fs = fs
        self.n_mels = n_mels
        self.lfr_m = lfr_m
        self.lfr_n = lfr_n
        self.frame_len = int(round(frame_length * fs / 1000))   # 400
        self.hop_length = int(round(frame_shift * fs / 1000))   # 160

        # FFT size: next power-of-2 >= frame_len (precomputed once)
        _n_fft = 1
        while _n_fft < self.frame_len:
            _n_fft <<= 1
        self._fft_size = _n_fft  # 512

        # Hamming window (precomputed once)
        t = np.arange(self.frame_len, dtype=np.float64)
        self._window = (0.54 - 0.46 * np.cos(2.0 * np.pi * t / (self.frame_len - 1))).astype(np.float64)

        # Mel filterbank matrix (precomputed once, shape: n_mels x FFT bins).
        # Implement the librosa HTK/norm=None calculation directly so service
        # startup does not import numba (which is often incompatible with the
        # NumPy version bundled in the device runtime image).
        self._mel_basis = self._build_htk_mel_basis(
            fs=fs,
            n_fft=_n_fft,
            n_mels=n_mels,
            fmin=20.0,
            fmax=fs / 2,
        )

        self.cmvn_means = None
        self.cmvn_vars = None
        if cmvn_file and os.path.exists(cmvn_file):
            self._load_cmvn(cmvn_file)

    def _load_cmvn(self, cmvn_file):
        """Load CMVN from FunASR Nnet format (<AddShift>/<Rescale> tags).

        Matches funasr/frontends/wav_frontend.py load_cmvn() exactly.
        """
        means_list = []
        vars_list = []
        try:
            with open(cmvn_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            for i in range(len(lines)):
                line_item = lines[i].split()
                if not line_item:
                    continue
                if line_item[0] == "<AddShift>":
                    line_item = lines[i + 1].split()
                    if line_item[0] == "<LearnRateCoef>":
                        add_shift_line = line_item[3:(len(line_item) - 1)]
                        means_list = list(add_shift_line)
                elif line_item[0] == "<Rescale>":
                    line_item = lines[i + 1].split()
                    if line_item[0] == "<LearnRateCoef>":
                        rescale_line = line_item[3:(len(line_item) - 1)]
                        vars_list = list(rescale_line)
            self.cmvn_means = np.array(means_list, dtype=np.float32)
            self.cmvn_vars = np.array(vars_list, dtype=np.float32)
            print(f"NumpyWavFrontend: CMVN loaded — dim={len(self.cmvn_means)}")
        except Exception as e:
            print(f"NumpyWavFrontend: CMVN load failed ({e}), proceeding without normalization")
            self.cmvn_means = None
            self.cmvn_vars = None

    @staticmethod
    def _build_htk_mel_basis(fs, n_fft, n_mels, fmin, fmax):
        """Build the same triangular HTK Mel bank as librosa norm=None."""
        fft_freqs = np.linspace(0.0, fs / 2.0, 1 + n_fft // 2)

        def hz_to_mel(freq):
            return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)

        def mel_to_hz(mels):
            return 700.0 * (10.0 ** (np.asarray(mels) / 2595.0) - 1.0)

        mel_frequencies = mel_to_hz(
            np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
        )
        frequency_diff = np.diff(mel_frequencies)
        ramps = mel_frequencies[:, np.newaxis] - fft_freqs[np.newaxis, :]

        lower = -ramps[:-2] / frequency_diff[:-1, np.newaxis]
        upper = ramps[2:] / frequency_diff[1:, np.newaxis]
        return np.maximum(0.0, np.minimum(lower, upper)).astype(np.float64)

    def init_cache(self, cache):
        """No-op: compatible with WavFrontendOnline.init_cache interface."""
        pass

    def _compute_fbank(self, waveform: np.ndarray) -> np.ndarray:
        """Compute log mel filterbank features matching FunASR WavFrontendOnline."""
        wav = waveform.astype(np.float64) * 32768.0  # match FunASR: waveform * (1 << 15)

        # Pre-emphasis (in-place via diff to avoid extra alloc)
        if len(wav) > 1:
            wav[1:] -= 0.97 * wav[:-1]

        frame_len = self.frame_len
        frame_shift = self.hop_length
        n_fft = self._fft_size

        num_frames = max(0, 1 + (len(wav) - frame_len) // frame_shift)
        if num_frames == 0:
            return np.zeros((0, self.n_mels), dtype=np.float32)

        # Strided framing — zero-copy view via as_strided
        itemsize = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            wav,
            shape=(num_frames, frame_len),
            strides=(frame_shift * itemsize, itemsize),
        ).copy()  # copy needed before in-place ops

        # Remove DC offset per frame, apply window
        frames -= frames.mean(axis=1, keepdims=True)
        frames *= self._window

        # Zero-pad to n_fft and compute power spectrum
        if n_fft > frame_len:
            frames = np.concatenate(
                [frames, np.zeros((num_frames, n_fft - frame_len), dtype=np.float64)],
                axis=1,
            )
        spec = np.abs(_scipy_fft.rfft(frames, n=n_fft)) ** 2   # (T, n_fft//2+1)

        # Mel filterbank (precomputed matrix, shape n_mels x bins)
        mel_energy = spec @ self._mel_basis.T               # (T, n_mels)

        return np.log(np.maximum(mel_energy, 1e-10)).astype(np.float32)

    def _apply_cmvn(self, feat: np.ndarray) -> np.ndarray:
        """Apply CMVN: (feat + means) * vars — matches FunASR apply_cmvn."""
        if self.cmvn_means is not None and self.cmvn_vars is not None:
            n = feat.shape[-1]
            feat = (feat + self.cmvn_means[:n]) * self.cmvn_vars[:n]
        return feat.astype(np.float32)

    def _apply_lfr(self, feat: np.ndarray) -> np.ndarray:
        """Stack lfr_m consecutive frames with stride lfr_n (fully vectorized)."""
        T, D = feat.shape
        m, n = self.lfr_m, self.lfr_n
        left_pad = (m - 1) // 2  # = 3 for lfr_m=7
        out_T = max(1, (T + n - 1) // n)
        # Pad: left_pad copies of first frame + feat + right-pad with last frame
        right_pad = (out_T - 1) * n + m - T - left_pad
        right_pad = max(right_pad, 0)
        padded = np.concatenate([
            np.tile(feat[:1], (left_pad, 1)),
            feat,
            np.tile(feat[-1:], (right_pad, 1)),
        ], axis=0)  # (left_pad + T + right_pad, D)
        # Build index array for all output frames at once
        row_idx = np.arange(m)[None, :] + n * np.arange(out_T)[:, None]  # (out_T, m)
        row_idx = np.clip(row_idx, 0, padded.shape[0] - 1)
        return padded[row_idx].reshape(out_T, m * D).astype(np.float32)

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """Full pipeline: fbank -> LFR -> CMVN. Returns (T_out, D_out) float32."""
        feat = self._compute_fbank(waveform)   # (T, n_mels)
        feat = self._apply_lfr(feat)           # (T', n_mels * lfr_m)
        feat = self._apply_cmvn(feat)          # CMVN always after LFR (FunASR default)
        return feat

    def extract_incremental(self, new_samples: np.ndarray,
                            fbank_cache: np.ndarray,
                            max_fbank_frames: int) -> tuple:
        """Incremental fbank: only compute fbank on new_samples, append to cache.

        Returns (updated_fbank_cache, lfr_cmvn_features).
        Avoids recomputing fbank for the entire 3s window on every call.

        Args:
            new_samples:       new audio samples (float32, range [-1, 1])
            fbank_cache:       accumulated fbank frames from previous calls, shape (T, n_mels)
            max_fbank_frames:  maximum frames to keep in cache (e.g. 300 for 3s at 10ms/frame)
        """
        new_feat = self._compute_fbank(new_samples)   # only new audio
        if new_feat.shape[0] == 0:
            return fbank_cache, None

        if fbank_cache.shape[0] == 0:
            updated = new_feat
        else:
            updated = np.concatenate([fbank_cache, new_feat], axis=0)

        # Rolling window: keep only the most recent max_fbank_frames
        if updated.shape[0] > max_fbank_frames:
            updated = updated[-max_fbank_frames:]

        # LFR + CMVN on the full accumulated buffer
        feat = self._apply_lfr(updated)
        feat = self._apply_cmvn(feat)
        return updated, feat


DEFAULT_KEYWORD = "你好小检"
PLAYBACK_SUFFIX_THRESHOLDS = {"小": 0.10, "检": 0.05}


class SanmKWSOnlineBModel:
    def __init__(self, model_dir: Union[str, Path], bmodel_path: str, dev_id: int = 0, threshold: float = 0.5,logger_level: str="INFO"):
        self.status = 0
        self.logger = Logger.Log("service_kws/model", logger_level)
        self.threshold = threshold
        self.token_threshold = threshold
        self.playback_prefix_threshold = None
        # “你好小检”和“你好米特”全部字使用前端阈值；其他“你好...”关键词的
        # “你/好”使用前端阈值，后缀使用代码配置，并保留全字分数下限。
        self.default_token_threshold = 0.50
        # 内置逐字阈值可以按完整唤醒词覆盖。
        self.token_thresholds = {
            "爱": 0.001,
            "迪": 0.005,
        }
        self.keyword_token_thresholds = {}
        self.optional_token_floors = {"爱": 0.001, "迪": 0.005}
        self.min_all_token_score = 0.10
        self.dev_id = dev_id
        self.bmodel_path = bmodel_path
        self.chunk_size = [4, 8, 4]
        self.max_accum_frames = 48

        try:
            self.logger.info(f"Loading BMODEL from: {bmodel_path}")
            self.net = sail.Engine(bmodel_path, dev_id, sail.IOMode.SYSIO)
        except Exception as e:
            self.logger.info(f"Error loading BMODEL: {str(e)}")
            traceback.print_exc()
            return

        self.graph_name = self.net.get_graph_names()[0]
        self.input_name = self.net.get_input_names(self.graph_name)[0]
        self.input_name2 = self.net.get_input_names(self.graph_name)[1]
        self.output_name = self.net.get_output_names(self.graph_name)[0]
        self.input_shape = self.net.get_input_shape(self.graph_name, self.input_name)
        self.logger.info(f"Model loaded successfully. Input shape: {self.input_shape}")
        self.status = 1

        model_dir = Path(model_dir)
        config_file = model_dir / "inference_sanm_6e_320_256_fdim40_t2602_online.yaml"
        if not config_file.exists():
            config_file = model_dir / "config.yaml"
        self.config = self._read_config(config_file)
        self.logger.info(f"Using config: {config_file}")

        cmvn_file = model_dir / "am.mvn.dim40_l3r3"
        if not cmvn_file.exists():
            cmvn_file = model_dir / "global_cmvn"

        frontend_conf = self.config.get("frontend_conf", {}).copy()

        self.frontend = NumpyWavFrontend(
            fs=16000,
            n_mels=frontend_conf.get("n_mels", 40),
            frame_length=frontend_conf.get("frame_length", 25),
            frame_shift=frontend_conf.get("frame_shift", 10),
            lfr_m=frontend_conf.get("lfr_m", 7),
            lfr_n=frontend_conf.get("lfr_n", 6),
            cmvn_file=str(cmvn_file) if cmvn_file.exists() else None
        )

        vocab_file = model_dir / "tokens_2602.txt"
        if not vocab_file.exists():
            vocab_file = model_dir / "tokens.txt"
        self.vocab = self._load_vocab(vocab_file)
        self.token_to_id = {token: idx for idx, token in self.vocab.items()}
        self.blank_id = 0
        self.keywords_str = DEFAULT_KEYWORD
        self.set_keywords(self.keywords_str)
        self.last_debug_result = {}
        self.inference_count = 0
        self.feats_dim = self.input_shape[2]
        self.bmodel_window_size = self.input_shape[1]
        self.bmodel_window_stride = self.chunk_size[1]
        # Number of waveform samples required to produce a complete fixed-size
        # BMODEL feature window.  Keep this derived from the model/frontend
        # configuration instead of relying on a hard-coded audio duration.
        self.required_audio_samples = max(
            self.frontend.frame_len,
            (
                self.bmodel_window_size * self.frontend.lfr_n - 1
            ) * self.frontend.hop_length + self.frontend.frame_len,
        )
        self._stream_chunks = []
        expected_stream_frames = sum(self.chunk_size)
        if self.input_shape[1] != expected_stream_frames:
            self.logger.info(
                f"BMODEL input frames is {self.input_shape[1]}, but ONNX streaming path expects "
                f"{expected_stream_frames}. Running overlapped-window mode to approximate onnx_test.py."
            )
        self._init_stream_cache()

    def _read_config(self, config_path: Path) -> dict:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def _load_vocab(self, vocab_file: Path) -> Dict[int, str]:
        vocab = {}
        with open(vocab_file, 'r', encoding='utf-8') as f:
            for line in f:
                token = line.strip()
                if token:
                    vocab[len(vocab)] = token
        return vocab

    def _parse_keywords(self, keywords_str: str):
        keywords_token = {}
        keywords_idxset = {self.blank_id}

        keywords_list = [
            keyword for keyword in keywords_str.strip().replace(' ', '').split(',')
            if keyword
        ]
        for keyword in keywords_list:
            token_ids = []
            for ch in keyword:
                token_id = self.token_to_id.get(ch)
                if token_id is None:
                    token_id = self.token_to_id.get('<unk>', self.blank_id)
                token_ids.append(token_id)
                keywords_idxset.add(token_id)
            keywords_token[keyword] = {"token_id": tuple(token_ids)}
        return keywords_token, keywords_idxset

    def set_keywords(self, keywords: Union[str, list, tuple, set]):
        if isinstance(keywords, str):
            keywords_str = keywords
        else:
            keywords_str = ",".join(str(keyword) for keyword in keywords)

        self.keywords_str = keywords_str
        self.keywords_token, self.keywords_idxset = self._parse_keywords(keywords_str)
        self.logger.info(f"Using keywords: {list(self.keywords_token.keys())}")

    def _ctc_prefix_beam_search(
        self,
        ctc_probs: np.ndarray,
        keywords_tokenset: set,
        score_beam_size: int = 5,
        path_beam_size: int = 50,
    ):
        """
        Keyword-constrained CTC prefix beam search.

        Important change:
        The old implementation selected top-K tokens from the ENTIRE vocabulary
        first, and only then filtered to keyword tokens. If "爱" was not in the
        global top-K for a frame, it was discarded before keyword matching.

        This version ranks only the allowed keyword tokens (+ blank), so a weak
        "爱" token can stay in the search path.  The final global threshold is
        still computed from the required anchor characters.
        """
        from collections import defaultdict

        maxlen = ctc_probs.shape[0]
        cur_hyps = [(tuple(), (1.0, 0.0, []))]

        allowed_ids = sorted(int(x) for x in keywords_tokenset)
        token_peak_probs = {int(x): 0.0 for x in allowed_ids}

        for t in range(maxlen):
            probs = ctc_probs[t]
            next_hyps = defaultdict(lambda: (0.0, 0.0, []))

            # Track peak probability for each keyword token for diagnostics.
            for idx in allowed_ids:
                p = float(probs[idx])
                if p > token_peak_probs[idx]:
                    token_peak_probs[idx] = p

            # Rank ONLY keyword-related tokens, not the whole vocabulary.
            ranked_allowed = sorted(
                allowed_ids,
                key=lambda idx: float(probs[idx]),
                reverse=True,
            )

            filter_index = []
            for idx in ranked_allowed[:score_beam_size]:
                ps = float(probs[idx])
                token = self.vocab.get(int(idx), "")

                # Beam inclusion floors only control whether a path survives.
                # They are intentionally much lower than wake thresholds.
                if idx == self.blank_id:
                    beam_floor = 1e-4
                elif token == "爱":
                    beam_floor = 1e-4
                else:
                    beam_floor = 1e-3

                if ps > beam_floor:
                    filter_index.append(int(idx))

            if not filter_index:
                continue

            for s_id in filter_index:
                ps = float(probs[s_id])
                for prefix, (pb, pnb, cur_nodes) in cur_hyps:
                    last = prefix[-1] if len(prefix) > 0 else None

                    if s_id == self.blank_id:
                        n_pb, n_pnb, nodes = next_hyps[prefix]
                        n_pb = n_pb + pb * ps + pnb * ps
                        nodes = list(cur_nodes)
                        next_hyps[prefix] = (n_pb, n_pnb, nodes)

                    elif s_id == last:
                        if not math.isclose(pnb, 0.0, abs_tol=1e-6):
                            n_pb, n_pnb, nodes = next_hyps[prefix]
                            n_pnb = n_pnb + pnb * ps
                            nodes = list(cur_nodes)
                            if nodes and ps > nodes[-1]["prob"]:
                                nodes[-1]["prob"] = ps
                                nodes[-1]["frame"] = t
                            next_hyps[prefix] = (n_pb, n_pnb, nodes)

                        if not math.isclose(pb, 0.0, abs_tol=1e-6):
                            n_prefix = prefix + (s_id,)
                            n_pb, n_pnb, nodes = next_hyps[n_prefix]
                            n_pnb = n_pnb + pb * ps
                            nodes = list(cur_nodes)
                            nodes.append({"token": s_id, "frame": t, "prob": ps})
                            next_hyps[n_prefix] = (n_pb, n_pnb, nodes)

                    else:
                        n_prefix = prefix + (s_id,)
                        n_pb, n_pnb, nodes = next_hyps[n_prefix]

                        # Keep a representative node sequence for this merged
                        # prefix. When this prefix is first created, append the
                        # new emitted token.
                        if not nodes:
                            nodes = list(cur_nodes)
                            nodes.append({"token": s_id, "frame": t, "prob": ps})
                        elif len(nodes) < len(n_prefix):
                            nodes = list(cur_nodes)
                            nodes.append({"token": s_id, "frame": t, "prob": ps})
                        elif ps > nodes[-1]["prob"]:
                            nodes = list(nodes)
                            nodes[-1] = {"token": s_id, "frame": t, "prob": ps}

                        n_pnb = n_pnb + pb * ps + pnb * ps
                        next_hyps[n_prefix] = (n_pb, n_pnb, nodes)

            next_hyps = sorted(
                next_hyps.items(),
                key=lambda x: x[1][0] + x[1][1],
                reverse=True,
            )
            cur_hyps = next_hyps[:path_beam_size]

        self.last_token_peak_probs = {
            self.vocab.get(int(idx), str(idx)): float(prob)
            for idx, prob in token_peak_probs.items()
            if int(idx) != self.blank_id
        }

        return [(y[0], y[1][0] + y[1][1], y[1][2]) for y in cur_hyps]

    @staticmethod
    def _is_sublist(main_list, check_list):
        if len(main_list) < len(check_list):
            return -1
        if len(main_list) == len(check_list):
            return 0 if list(main_list) == list(check_list) else -1
        for i in range(len(main_list) - len(check_list) + 1):
            if main_list[i] == check_list[0]:
                if all(main_list[i + j] == check_list[j] for j in range(len(check_list))):
                    return i
        return -1

    def _init_stream_cache(self):
        self.cache = {
            "frontend": {},
            "encoder": {
                "feats": np.zeros(
                    (1, self.chunk_size[0] + self.chunk_size[2], self.feats_dim),
                    dtype=np.float32,
                ),
                "encoder_out": None,
                "encoder_out_lens": None,
            },
        }
        self.frontend.init_cache(self.cache["frontend"])

    def reset(self):
        self._init_stream_cache()
        self._stream_chunks = []

    def _extract_features(self, samples: np.ndarray, is_final: bool):
        feat = self.frontend.extract(samples.astype(np.float32))
        if feat is None or feat.shape[0] == 0:
            return None, None
        feats_np = feat[np.newaxis]  # (1, T, D)
        feats_len_np = np.array([feat.shape[0]], dtype=np.int32)
        return feats_np, feats_len_np

    def _fit_bmodel_input(self, speech: np.ndarray):
        batch_size, max_time, feat_dim = self.input_shape
        actual_time = speech.shape[1]

        if speech.shape[2] != feat_dim:
            min_dim = min(speech.shape[2], feat_dim)
            adjusted = np.zeros((1, actual_time, feat_dim), dtype=np.float32)
            adjusted[0, :, :min_dim] = speech[0, :, :min_dim]
            speech = adjusted

        valid_time = min(actual_time, max_time)
        padded = np.zeros((batch_size, max_time, feat_dim), dtype=np.float32)
        padded[0, :valid_time, :] = speech[0, :valid_time, :]
        padded = np.ascontiguousarray(padded)
        # The second BMODEL input is the number of real feature frames.  Passing
        # max_time here marks the zero padding as speech and can make the CTC
        # head collapse to blank for short utterances.
        length_arr = np.array([valid_time], dtype=np.int32)
        return padded, length_arr, valid_time

    def _run_bmodel_encoder(self, speech: np.ndarray) -> np.ndarray:
        padded, length_arr, valid_time = self._fit_bmodel_input(speech)
        inputs = {self.input_name: padded, self.input_name2: length_arr}

        self.inference_count += 1
        start_time = time.time()
        outputs = self.net.process(self.graph_name, inputs)
        infer_time = time.time() - start_time
        self.logger.debug(f"Inference time: {infer_time:.4f}s")

        ctc_output = np.asarray(
            outputs[self.output_name][:, :valid_time, :], dtype=np.float32
        )
        if ctc_output.size == 0:
            return ctc_output
        if not np.all(np.isfinite(ctc_output)):
            raise ValueError("BMODEL output contains NaN or Inf")

        raw_min = float(ctc_output.min())
        raw_max = float(ctc_output.max())
        row_sum = ctc_output.sum(axis=-1, keepdims=True)
        applied_softmax = False
        if ctc_output.min() < 0.0 or ctc_output.max() > 1.0001 or not np.allclose(
            row_sum.mean(), 1.0, atol=1e-2
        ):
            ctc_output = ctc_output - ctc_output.max(axis=-1, keepdims=True)
            ctc_output = np.exp(ctc_output)
            ctc_output = ctc_output / ctc_output.sum(axis=-1, keepdims=True)
            applied_softmax = True

        self.last_encoder_debug = {
            "input_frames": int(length_arr[0]),
            "output_shape": tuple(int(v) for v in ctc_output.shape),
            "raw_min": raw_min,
            "raw_max": raw_max,
            "raw_row_sum_mean": float(row_sum.mean()),
            "softmax_applied": applied_softmax,
            "blank_mean": float(ctc_output[..., self.blank_id].mean()),
            "blank_peak": float(ctc_output[..., self.blank_id].max()),
        }
        return ctc_output.astype(np.float32)

    def _set_first_chunk_context(self, feat_pre: np.ndarray):
        left = self.chunk_size[2]
        right_slots = self.chunk_size[0]
        context = np.zeros_like(self.cache["encoder"]["feats"])
        take = min(right_slots, feat_pre.shape[1])
        if take > 0:
            context[:, left:left + take, :] = feat_pre[:, :take, :]
        self.cache["encoder"]["feats"] = context

    def _encode_chunk(self, speech: np.ndarray, tail_chunk: bool = False):
        encoder_cache = self.cache["encoder"]
        if tail_chunk:
            model_input = encoder_cache["feats"]
        else:
            model_input = np.concatenate((encoder_cache["feats"], speech), axis=1)
            keep = self.chunk_size[0] + self.chunk_size[2]
            encoder_cache["feats"] = model_input[:, -keep:, :]

        ctc_probs = self._run_bmodel_encoder(model_input)
        encoder_out_len = ctc_probs.shape[1]
        real_start_pos = self.chunk_size[0]

        if encoder_out_len >= self.chunk_size[0] + self.chunk_size[1]:
            real_end_pos = self.chunk_size[0] + self.chunk_size[1]
        elif encoder_out_len > self.chunk_size[0]:
            real_end_pos = encoder_out_len
        else:
            return

        new_chunk = ctc_probs[:, real_start_pos:real_end_pos, :]
        if encoder_cache["encoder_out"] is None:
            encoder_out = new_chunk
        else:
            encoder_out = np.concatenate((encoder_cache["encoder_out"], new_chunk), axis=1)

        if self.max_accum_frames > 0 and encoder_out.shape[1] > self.max_accum_frames:
            encoder_out = encoder_out[:, -self.max_accum_frames:, :]

        encoder_cache["encoder_out"] = encoder_out
        encoder_cache["encoder_out_lens"] = np.array([encoder_out.shape[1]], dtype=np.int32)

    def _infer_streaming(self, waveform: np.ndarray, ignore_prefix_samples: int = 0):
        self.reset()
        chunk_stride_samples = int(self.chunk_size[1] * 960)
        first_chunk_padding_samples = int(self.chunk_size[2] * 960)

        audio_sample_pre = waveform[:first_chunk_padding_samples]
        feat_pre, _ = self._extract_features(audio_sample_pre, is_final=False)
        audio_sample = waveform[first_chunk_padding_samples:]
        audio_chunks = int(len(audio_sample) // chunk_stride_samples)

        for i in range(audio_chunks):
            if i == 0 and feat_pre is not None:
                self._set_first_chunk_context(feat_pre)
            chunk = audio_sample[
                i * chunk_stride_samples: (i + 1) * chunk_stride_samples
            ]
            speech, _ = self._extract_features(chunk, is_final=False)
            if speech is not None:
                self._encode_chunk(speech, tail_chunk=False)

        tail_audio_sample = audio_sample[audio_chunks * chunk_stride_samples:]
        if len(tail_audio_sample) < 960:
            self._encode_chunk(self.cache["encoder"]["feats"], tail_chunk=True)
        elif len(tail_audio_sample) <= first_chunk_padding_samples:
            speech, _ = self._extract_features(tail_audio_sample, is_final=True)
            if speech is not None:
                self._encode_chunk(speech, tail_chunk=False)
        else:
            speech, _ = self._extract_features(tail_audio_sample, is_final=False)
            if speech is not None:
                self._encode_chunk(speech, tail_chunk=False)
            self._encode_chunk(self.cache["encoder"]["feats"], tail_chunk=True)

        encoder_out = self.cache["encoder"]["encoder_out"]
        if encoder_out is None:
            return "", 0.0
        # Keep earlier waveform as encoder context, then exclude its CTC frames
        # from the next wake decision. The service bounds the window to 2 s.
        samples_per_frame = self.frontend.hop_length * self.frontend.lfr_n
        first_frame = (ignore_prefix_samples + samples_per_frame - 1) // samples_per_frame
        return self._postprocess(encoder_out[0, first_frame:])

    def _infer_full_utterance(self, waveform: np.ndarray):
        self._init_stream_cache()
        feat = self.frontend.extract(waveform.astype(np.float32))
        if feat is None or feat.shape[0] == 0:
            return "", 0.0
        feats_np = feat[np.newaxis]  # (1, T, D)
        ctc_output = self._run_bmodel_encoder(feats_np)
        return self._postprocess(ctc_output[0])

    def _infer_bmodel_windows(self, waveform: np.ndarray):
        self._init_stream_cache()
        feat = self.frontend.extract(waveform.astype(np.float32))
        if feat is None or feat.shape[0] == 0:
            return "", 0.0
        feats_np = feat[np.newaxis]  # (1, T, D)
        total_frames = feats_np.shape[1]
        window_size = self.bmodel_window_size
        stride = self.bmodel_window_stride
        center_offset = min(self.chunk_size[0], max(0, (window_size - stride) // 2))

        chunks = []
        start = 0
        while start < total_frames:
            end = min(start + window_size, total_frames)
            window = feats_np[:, start:end, :]
            ctc_output = self._run_bmodel_encoder(window)

            valid_start = center_offset
            valid_end = min(valid_start + stride, ctc_output.shape[1])
            if valid_end > valid_start:
                chunks.append(ctc_output[:, valid_start:valid_end, :])

            if end >= total_frames:
                break
            start += stride

        if not chunks:
            return "", 0.0
        merged = np.concatenate(chunks, axis=1)
        if self.max_accum_frames > 0 and merged.shape[1] > self.max_accum_frames:
            merged = merged[:, -self.max_accum_frames:, :]
        return self._postprocess(merged[0])

    def __call__(self, input_data: np.ndarray, is_final: bool = False, *,
                 ignore_prefix_samples: int = 0) -> (str, float):
        if self.status != 1:
            self.logger.info("Model not initialized properly.")
            return "", 0.0

        try:
            # 直接使用输入的numpy数组
            waveform = input_data.squeeze().astype(np.float32)
            if len(waveform) == 0:
                return "", 0.0

            if not is_final:
                self._stream_chunks.append(waveform)
                return "", 0.0

            if self._stream_chunks:
                self._stream_chunks.append(waveform)
                waveform = np.concatenate(self._stream_chunks).astype(np.float32)
                self._stream_chunks = []

            # The compiled BMODEL consumes a fixed-size feature window.  Pad a
            # short utterance to the exact waveform length needed to generate
            # that window; otherwise the model never receives enough frames.
            if len(waveform) < self.required_audio_samples:
                original_samples = len(waveform)
                waveform = np.pad(
                    waveform,
                    (0, self.required_audio_samples - original_samples),
                )
                self.logger.info(
                    f"Audio too short ({original_samples} samples), padded to "
                    f"{self.required_audio_samples} samples for BMODEL inference"
                )

            if self.input_shape[1] == sum(self.chunk_size):
                return self._infer_streaming(waveform, ignore_prefix_samples)
            return self._infer_bmodel_windows(waveform)
        except Exception as e:
            self.logger.info(f"Inference error: {str(e)}")
            traceback.print_exc()
            return " ", 0.0

    def _postprocess(self, ctc_output: np.ndarray) -> (str, float):
        if ctc_output.size == 0:
            self.last_debug_result = {
                "best_text": "",
                "best_score": 0.0,
                "hit_keyword": "",
                "hit_score": 0.0,
                "best_candidate": {},
                "reject_reason": "empty_ctc_output",
                "token_peak_probs": {},
                "encoder": getattr(self, "last_encoder_debug", {}),
            }
            return "", 0.0

        hyps = self._ctc_prefix_beam_search(ctc_output, self.keywords_idxset)

        # Full-vocabulary greedy result is diagnostic only.  It makes it clear
        # whether the acoustic model emitted useful non-blank tokens even when
        # the keyword-constrained beam rejects them.
        greedy_ids = []
        previous_id = None
        for token_id in np.argmax(ctc_output, axis=-1).tolist():
            token_id = int(token_id)
            if token_id != self.blank_id and token_id != previous_id:
                greedy_ids.append(token_id)
            previous_id = token_id
        greedy_text = "".join(self.vocab.get(token_id, "") for token_id in greedy_ids)

        token_peaks_all = np.max(ctc_output, axis=0)
        top_count = min(8, token_peaks_all.shape[0])
        top_ids = np.argpartition(token_peaks_all, -top_count)[-top_count:]
        top_ids = top_ids[np.argsort(token_peaks_all[top_ids])[::-1]]
        top_tokens = [
            {
                "token": self.vocab.get(int(token_id), str(int(token_id))),
                "id": int(token_id),
                "peak": float(token_peaks_all[token_id]),
            }
            for token_id in top_ids
        ]

        best_text = ""
        best_score = 0.0
        if hyps:
            best_prefix_ids = hyps[0][0]
            best_score = float(hyps[0][1])
            best_text = "".join(
                self.vocab.get(int(token_id), "")
                for token_id in best_prefix_ids
                if int(token_id) != self.blank_id
            )

        hit_keyword = None
        hit_score = 0.0
        best_candidate = None
        reject_reason = ""

        # Match the complete keyword sequence and apply per-character gates.
        # 默认关键词和“你好米特”使用全字整词分数，其他“你好...”使用“你/好”分数。
        for one_hyp in hyps:
            prefix_ids = one_hyp[0]
            prefix_nodes = one_hyp[2]
            if len(prefix_ids) != len(prefix_nodes):
                continue

            for word, info in self.keywords_token.items():
                lab = info["token_id"]
                offset = self._is_sublist(prefix_ids, lab)
                if offset == -1:
                    continue

                overrides = self.keyword_token_thresholds.get(word, {})
                token_details = []
                passed = True
                all_probs = []
                scoring_probs = []
                use_playback_thresholds = word == DEFAULT_KEYWORD and self.playback_prefix_threshold is not None

                for local_idx, token_id in enumerate(lab):
                    node = prefix_nodes[offset + local_idx]
                    prob = float(node["prob"])
                    token = self.vocab.get(int(token_id), "")
                    optional_floor = self.optional_token_floors.get(token)
                    is_optional = optional_floor is not None
                    uses_frontend_threshold = word in (DEFAULT_KEYWORD, "你好米特") or token in ("你", "好")
                    score_token = uses_frontend_threshold or not word.startswith("你好")
                    if use_playback_thresholds:
                        token_thr = PLAYBACK_SUFFIX_THRESHOLDS.get(token, self.playback_prefix_threshold)
                        score_token = token not in PLAYBACK_SUFFIX_THRESHOLDS
                    elif uses_frontend_threshold:
                        token_thr = float(self.token_threshold)
                    else:
                        token_thr = float(self.token_thresholds.get(token, self.default_token_threshold))
                    token_thr = overrides.get(token, token_thr)
                    if score_token:
                        scoring_probs.append(prob)

                    all_probs.append(prob)
                    token_details.append({
                        "token": token,
                        "prob": prob,
                        "threshold": token_thr,
                        "optional": is_optional,
                    })
                    if prob < token_thr:
                        passed = False

                if scoring_probs:
                    geom_score = float(
                        np.prod(scoring_probs) ** (1.0 / len(scoring_probs))
                    )
                else:
                    geom_score = 0.0
                if all_probs:
                    all_token_score = float(
                        np.prod(all_probs) ** (1.0 / len(all_probs))
                    )
                else:
                    all_token_score = 0.0

                candidate = {
                    "keyword": word,
                    "score": geom_score,
                    "all_token_score": all_token_score,
                    "tokens": token_details,
                    "passed_token_thresholds": passed,
                }

                if best_candidate is None or geom_score > best_candidate["score"]:
                    best_candidate = candidate

                if not passed:
                    reject_reason = "token_threshold"
                    continue

                if all_token_score < self.min_all_token_score:
                    reject_reason = "all_token_score"
                    continue

                if geom_score < self.threshold:
                    reject_reason = "global_threshold"
                    continue

                hit_keyword = word
                hit_score = geom_score
                reject_reason = ""
                break

            if hit_keyword is not None:
                break

        self.last_debug_result = {
            "best_text": best_text,
            "best_score": float(best_score),
            "hit_keyword": hit_keyword or "",
            "hit_score": float(hit_score),
            "threshold": float(self.threshold),
            "token_threshold": float(self.token_threshold),
            "default_token_threshold": float(self.default_token_threshold),
            "token_thresholds": dict(self.token_thresholds),
            "optional_token_floors": dict(self.optional_token_floors),
            "min_all_token_score": float(self.min_all_token_score),
            "best_candidate": best_candidate or {},
            "reject_reason": reject_reason,
            "token_peak_probs": getattr(self, "last_token_peak_probs", {}),
            "greedy_text": greedy_text,
            "top_tokens": top_tokens,
            "encoder": getattr(self, "last_encoder_debug", {}),
        }

        if hit_keyword is not None:
            return hit_keyword, float(hit_score)

        # 候选词未通过逐字/整词检查时不能作为成功结果返回。
        # 候选文本和分数仍保留在last_debug_result中，供日志诊断。
        return "", 0.0

    def get_last_debug_result(self) -> dict:
        return self.last_debug_result

    def get_status(self) -> int:
        return self.status

    def get_threshold(self) -> float:
        return self.threshold

    def get_token_threshold(self) -> float:
        return self.token_threshold

    def set_threshold(self, threshold: float, token_threshold: Union[float, None] = None, *,
                      playback_prefix_threshold: Union[float, None] = None):
        self.threshold = threshold
        self.token_threshold = threshold if token_threshold is None else token_threshold
        self.playback_prefix_threshold = playback_prefix_threshold

    def close(self):
        if hasattr(self, "net") and self.net is not None:
            if hasattr(self.net, "free"):
                try:
                    self.net.free()
                except Exception as e:
                    self.logger.info(f"Engine free failed: {str(e)}")
            self.net = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

def load_audio(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    waveform, sr = sf.read(audio_path)
    if waveform.ndim > 1:
        waveform = waveform[:, 0]
    if sr != target_sr:
        divisor = math.gcd(int(sr), int(target_sr))
        waveform = resample_poly(
            waveform.astype(np.float32),
            target_sr // divisor,
            int(sr) // divisor,
        )
    return waveform.astype(np.float32)

def collect_audio_files(audio_path: str):
    if os.path.isfile(audio_path):
        return [audio_path]

    audio_extensions = ["*.wav", "*.mp3", "*.flac", "*.m4a", "*.ogg"]
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(glob.glob(os.path.join(audio_path, ext)))
    return sorted(audio_files)

def predict_audio_files(kws_model: SanmKWSOnlineBModel, audio_path: str):
    audio_files = collect_audio_files(audio_path)
    if not audio_files:
        print(f"No audio files found: {audio_path}")
        return

    total_files = len(audio_files)
    detected_count = 0
    print(f"Found {total_files} audio files")

    for index, wav_file in enumerate(audio_files, start=1):
        filename = os.path.basename(wav_file)
        try:
            waveform = load_audio(wav_file)
            text, confidence = kws_model(waveform, is_final=True)
            detected = confidence >= kws_model.get_threshold()
            if detected:
                detected_count += 1

            status = "DETECTED" if detected else "NOT detected"
            print(
                f"[{index}/{total_files}] {filename}: {status}, "
                f"text={text}, confidence={confidence:.4f}"
            )
        except Exception as e:
            print(f"[{index}/{total_files}] {filename}: error: {str(e)}")
            traceback.print_exc()

    detection_rate = detected_count / total_files * 100
    print("\n===== Detection Summary =====")
    print(f"Total files: {total_files}")
    print(f"Detected files: {detected_count}")
    print(f"Detection rate: {detection_rate:.2f}%")

def main():
    print("Starting KWS prediction...")

    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Keyword Spotting Prediction")
    parser.add_argument("audio_path", nargs="?", default=None, help="Audio file or folder to predict")
    parser.add_argument("--folder_path", "--audio_dir", dest="folder_path", type=str, default=None, help="Audio folder to predict")
    parser.add_argument("--model_dir", type=str, default="speech_sanm_kws_phone-xiaoyun-commands-online", help="Model directory")
    parser.add_argument("--bmodel_path", type=str, default="models/CV186AH/encoder_fp32_1b.bmodel", help="Path to compiled BMODEL")
    parser.add_argument("--dev_id", type=int, default=0, help="Device ID")
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold")
    args = parser.parse_args()
    audio_path = args.folder_path or args.audio_path

    print(f"Model directory: {args.model_dir}")
    print(f"BMODEL: {args.bmodel_path}")
    print(f"Device ID: {args.dev_id}, Threshold: {args.threshold}")

    # 验证文件存在
    if not os.path.exists(args.model_dir):
        print(f"Error: Model directory not found: {args.model_dir}")
        return
    if not os.path.exists(args.bmodel_path):
        print(f"Error: BMODEL file not found: {args.bmodel_path}")
        return

    try:
        # 初始化模型
        kws_model = SanmKWSOnlineBModel(
            model_dir=args.model_dir,
            bmodel_path=args.bmodel_path,
            dev_id=args.dev_id,
            threshold=args.threshold
        )

        # 检查模型状态
        if kws_model.get_status() != 1:
            print("Model initialization failed. Aborting.")
            return

        if audio_path:
            if not os.path.exists(audio_path):
                print(f"Error: audio path not found: {audio_path}")
                return
            try:
                predict_audio_files(kws_model, audio_path)
            finally:
                kws_model.close()
            return

        # 生成模拟音频数据
        sample_rate = 16000
        duration = 3  # 秒
        num_samples = sample_rate * duration

        # 生成随机模拟音频数据，范围 -1.0 到 1.0（float32）
        input_data = np.random.uniform(low=-1.0, high=1.0, size=num_samples).astype(np.float32)

        print(f"Input data shape: {input_data.shape}, dtype: {input_data.dtype}")

        # 执行预测
        text, confidence = kws_model(input_data, is_final=True)

        # 输出结果
        print("\n===== Prediction Results =====")
        print(f"Detected Text: {text}")
        print(f"Confidence: {confidence:.4f}")

        # 判断是否检测到关键词
        if confidence >= args.threshold:
            print("✅ Keyword DETECTED")
        else:
            print("❌ Keyword NOT detected")
        kws_model.close()

    except Exception as e:
        print(f"Prediction failed: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()

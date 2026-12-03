import math
import time
import numpy as np

VALID_MIC_MODES = ("sum", "cardioid", "nlms", "left", "right")


class DualMicBeamformer:
    """Dual-microphone 16 kHz DSP processor converting stereo [L, R] blocks to mono."""

    def __init__(self, mode: str = "sum", sr: int = 16000, spacing_cm: float = 4.0):
        if mode not in VALID_MIC_MODES:
            raise ValueError(f"Unsupported mic mode {mode!r}; expected one of {VALID_MIC_MODES}")
        if sr <= 0:
            raise ValueError(f"Sample rate must be positive, got {sr}")
        if spacing_cm <= 0:
            raise ValueError(f"Mic spacing must be positive, got {spacing_cm}")

        self.mode = mode
        self.sr = int(sr)
        self.spacing_cm = float(spacing_cm)

        # Cardioid endfire fractional delay in samples: d = (spacing_m / c) * sr
        self._delay_samples = (self.spacing_cm / 100.0) / 343.0 * self.sr
        self._cardioid_hist_len = max(4, int(math.ceil(self._delay_samples)) + 2)
        self._hp_r = 0.96
        self._lp_alpha = 0.85
        self._lp_gain = 0.30

        # NLMS parameters (L = primary, R = ambient noise reference)
        self._nlms_taps = 32
        self._nlms_mu = 0.05
        self._nlms_eps = 1e-4
        self._nlms_leak = 0.9999

        self.reset()

    def reset(self) -> None:
        """Clear persistent cross-block filter and delay-line states."""
        self._r_hist_cardioid = np.zeros(self._cardioid_hist_len, dtype=np.float32)
        self._hp_prev_x = 0.0
        self._hp_prev_y = 0.0
        self._lp_prev_y = 0.0

        self._r_hist_nlms = np.zeros(self._nlms_taps - 1, dtype=np.float32)
        self._nlms_w = np.zeros(self._nlms_taps, dtype=np.float32)

        self._rms_l_ema = 0.0
        self._rms_r_ema = 0.0
        self._corr_ema = 0.0
        self.polarity_flipped = False
        self.active_tag = self.mode

    def _process_cardioid(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        n = len(left)
        r_ext = np.concatenate((self._r_hist_cardioid, right))
        offset = self._cardioid_hist_len

        # Fractional linear interpolation of R(t - delay_samples)
        idx_f = np.arange(n, dtype=np.float64) + offset - self._delay_samples
        idx0 = np.floor(idx_f).astype(np.int64)
        frac = (idx_f - idx0).astype(np.float32)
        r_delayed = (1.0 - frac) * r_ext[idx0] + frac * r_ext[idx0 + 1]

        diff = left - r_delayed
        out = np.empty(n, dtype=np.float32)

        hp_x = self._hp_prev_x
        hp_y = self._hp_prev_y
        lp_y = self._lp_prev_y
        hp_r = self._hp_r
        lp_a = self._lp_alpha
        lp_g = self._lp_gain

        for i in range(n):
            x = float(diff[i])
            hp_y = x - hp_x + hp_r * hp_y
            hp_x = x
            lp_y = lp_a * lp_y + lp_g * hp_y
            out[i] = lp_y

        self._hp_prev_x = hp_x
        self._hp_prev_y = hp_y
        self._lp_prev_y = lp_y
        self._r_hist_cardioid = r_ext[-self._cardioid_hist_len :].copy()
        return np.clip(out, -1.0, 1.0)

    def _process_nlms(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        n = len(left)
        taps = self._nlms_taps
        r_ext = np.concatenate((self._r_hist_nlms, right))
        out = np.empty(n, dtype=np.float32)

        w = self._nlms_w
        mu = self._nlms_mu
        eps = self._nlms_eps
        leak = self._nlms_leak

        for i in range(n):
            # Most recent `taps` samples of R ending at index (taps - 1 + i)
            x_vec = r_ext[i : i + taps][::-1]
            y = float(np.dot(w, x_vec))
            e = float(left[i]) - y
            norm = float(np.dot(x_vec, x_vec)) + eps
            w = np.clip(leak * w + (mu / norm) * e * x_vec, -2.0, 2.0)
            out[i] = e

        self._nlms_w = w.astype(np.float32, copy=False)
        self._r_hist_nlms = r_ext[-(taps - 1) :].copy()
        return np.clip(out, -1.0, 1.0)

    def _process_sum(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        rms_l = float(np.sqrt(np.mean(left ** 2)))
        rms_r = float(np.sqrt(np.mean(right ** 2)))
        self._rms_l_ema = 0.85 * self._rms_l_ema + 0.15 * rms_l
        self._rms_r_ema = 0.85 * self._rms_r_ema + 0.15 * rms_r

        if self._rms_l_ema > 1e-4 and self._rms_r_ema < 0.08 * self._rms_l_ema:
            self.polarity_flipped = False
            self.active_tag = "L-only"
            return left.copy()
        if self._rms_r_ema > 1e-4 and self._rms_l_ema < 0.08 * self._rms_r_ema:
            self.polarity_flipped = False
            self.active_tag = "R-only"
            return right.copy()

        if rms_l > 5e-4 and rms_r > 5e-4:
            lc = left - float(np.mean(left))
            rc = right - float(np.mean(right))
            denom = float(np.linalg.norm(lc) * np.linalg.norm(rc)) + 1e-8
            corr = float(np.dot(lc, rc)) / denom
            self._corr_ema = 0.85 * self._corr_ema + 0.15 * corr
            if self._corr_ema < -0.25:
                self.polarity_flipped = True
            elif self._corr_ema > 0.15:
                self.polarity_flipped = False

        if self.polarity_flipped:
            self.active_tag = "L-R(inv)"
            return np.ascontiguousarray(0.5 * (left - right), dtype=np.float32)

        self.active_tag = "L+R"
        return np.ascontiguousarray(0.5 * (left + right), dtype=np.float32)

    def process(self, stereo: np.ndarray) -> np.ndarray:
        """Convert an (N, 2) float32 [L, R] block into a contiguous (N,) float32 mono array."""
        arr = np.asarray(stereo, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected stereo shape (N, 2), got {arr.shape}")
        if arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)

        left = np.ascontiguousarray(arr[:, 0], dtype=np.float32)
        right = np.ascontiguousarray(arr[:, 1], dtype=np.float32)

        if self.mode == "sum":
            return self._process_sum(left, right)
        if self.mode == "left":
            self.polarity_flipped = False
            self.active_tag = "L"
            return left.copy()
        if self.mode == "right":
            self.polarity_flipped = False
            self.active_tag = "R"
            return right.copy()
        if self.mode == "cardioid":
            self.polarity_flipped = False
            self.active_tag = "cardioid"
            return self._process_cardioid(left, right)
        if self.mode == "nlms":
            self.polarity_flipped = False
            self.active_tag = "nlms"
            return self._process_nlms(left, right)
        raise ValueError(f"Unsupported mic mode {self.mode!r}")


if __name__ == "__main__":
    sr = 16000
    spacing_cm = 4.0
    delay = (spacing_cm / 100.0) / 343.0 * sr
    block = 256
    total = sr  # 1 second synthetic test
    t = np.arange(total, dtype=np.float64)
    freq = 1000.0
    omega = 2.0 * np.pi * freq / sr

    # 1. Check all 5 modes produce finite (N,) float32 outputs & measure per-block latency
    rng = np.random.default_rng(7)
    noise_stereo = rng.normal(0.0, 0.05, (total, 2)).astype(np.float32)
    print(f"DualMicBeamformer self-test (sr={sr} Hz, spacing={spacing_cm} cm, delay={delay:.3f} samples)")

    for mode in VALID_MIC_MODES:
        bf = DualMicBeamformer(mode=mode, sr=sr, spacing_cm=spacing_cm)
        outs = []
        t0 = time.perf_counter()
        for i in range(0, total, block):
            chunk = noise_stereo[i : i + block]
            y = bf.process(chunk)
            assert y.dtype == np.float32 and y.shape == (len(chunk),), f"{mode}: bad shape/dtype {y.shape}/{y.dtype}"
            assert np.all(np.isfinite(y)), f"{mode}: non-finite output"
            outs.append(y)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_blocks = total // block
        print(f"  [OK] mode={mode:<8} | 1.0s ({n_blocks} blocks): {elapsed_ms:5.2f} ms ({elapsed_ms / n_blocks:.3f} ms/blk)")

    # 2. Cardioid front-vs-rear rejection test on 1 kHz synthetic wave
    # Front wave: hits L at t, R at t - delay
    front_l = (0.3 * np.sin(omega * t)).astype(np.float32)
    front_r = (0.3 * np.sin(omega * (t - delay))).astype(np.float32)
    front_stereo = np.column_stack((front_l, front_r))

    # Rear wave: hits R at t, L at t - delay
    rear_r = (0.3 * np.sin(omega * t)).astype(np.float32)
    rear_l = (0.3 * np.sin(omega * (t - delay))).astype(np.float32)
    rear_stereo = np.column_stack((rear_l, rear_r))

    bf_front = DualMicBeamformer(mode="cardioid", sr=sr, spacing_cm=spacing_cm)
    bf_rear = DualMicBeamformer(mode="cardioid", sr=sr, spacing_cm=spacing_cm)
    y_front = np.concatenate([bf_front.process(front_stereo[i : i + block]) for i in range(0, total, block)])
    y_rear = np.concatenate([bf_rear.process(rear_stereo[i : i + block]) for i in range(0, total, block)])

    # Skip first 200 ms filter transient
    skip = int(0.2 * sr)
    rms_front = float(np.sqrt(np.mean(y_front[skip:] ** 2)))
    rms_rear = float(np.sqrt(np.mean(y_rear[skip:] ** 2)))
    rejection_db = 20.0 * math.log10(max(rms_front, 1e-12) / max(rms_rear, 1e-12))
    print(f"  Cardioid 1 kHz front_rms={rms_front:.5f}, rear_rms={rms_rear:.5f}, rejection={rejection_db:.2f} dB")
    assert rejection_db > 10.0, f"Expected >10 dB rear rejection, got {rejection_db:.2f} dB"
    print("  [PASS] Cardioid rear rejection > 10 dB")

    # 3. Inverted-polarity auto-fix test (R = -L)
    inv_stereo = np.column_stack((front_l, -front_l))
    bf_inv = DualMicBeamformer(mode="sum", sr=sr, spacing_cm=spacing_cm)
    y_inv = np.concatenate([bf_inv.process(inv_stereo[i : i + block]) for i in range(0, total, block)])
    in_rms = float(np.sqrt(np.mean(front_l[skip:] ** 2)))
    out_inv_rms = float(np.sqrt(np.mean(y_inv[skip:] ** 2)))
    assert bf_inv.polarity_flipped, "Expected polarity_flipped=True for R = -L"
    assert out_inv_rms > 0.9 * in_rms, f"Expected >0.9x RMS preserved, got {out_inv_rms:.5f} vs {in_rms:.5f}"
    print(f"  [PASS] Sum inverted-polarity auto-fix: tag={bf_inv.active_tag}, rms={out_inv_rms:.5f}/{in_rms:.5f}")

    # 4. Dead-channel fallback test (R = 0)
    dead_r_stereo = np.column_stack((front_l, np.zeros_like(front_l)))
    bf_dead = DualMicBeamformer(mode="sum", sr=sr, spacing_cm=spacing_cm)
    y_dead = np.concatenate([bf_dead.process(dead_r_stereo[i : i + block]) for i in range(0, total, block)])
    out_dead_rms = float(np.sqrt(np.mean(y_dead[skip:] ** 2)))
    assert bf_dead.active_tag == "L-only", f"Expected active_tag='L-only', got {bf_dead.active_tag!r}"
    assert out_dead_rms > 0.95 * in_rms, f"Expected >0.95x RMS preserved, got {out_dead_rms:.5f} vs {in_rms:.5f}"
    print(f"  [PASS] Sum dead-channel fallback: tag={bf_dead.active_tag}, rms={out_dead_rms:.5f}/{in_rms:.5f}")

r"""v7.1 Order-32 Normalized Sylvester-Hadamard (H32) Sketch-Residual Bit-Planes.

Equations:
    H = 2^{-5/2} [[1, 1], [1, -1]]^{\otimes 5},   H^T = H,   H^2 = I_32
    z_H = H z,   theta_H = fp16 max(2^{-14}, ||z_H||_inf / (8 - 1/16)),   u = z_H / theta_H
    b^(0) = [floor(u + 8)]_0^{15} - 15/2
    b^(1) = [floor(16*(u - b^(0)) + 8)]_0^{15} - 15/2
    Q_eps^H(z) = H^T [theta_H (b^(0) + eps * b^(1) / 16)]
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def _make_h32() -> np.ndarray:
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    M = H
    for _ in range(4):
        M = np.kron(M, H)
    return M / math.sqrt(32.0)


H32_MATRIX = _make_h32()


def fwht32(x: np.ndarray) -> np.ndarray:
    """Apply normalized H32 along the last axis in blocks of 32 (H^T = H, H^2 = I_32)."""
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    d = orig_shape[-1]
    if d % 32 != 0:
        raise ValueError(f"Last dim {d} must be a multiple of 32")
    blocks = arr.reshape(-1, d // 32, 32)
    out = blocks @ H32_MATRIX
    return out.reshape(orig_shape)


def pack_h32_planes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode (..., d) into H32 FP16 block scales + 4-bit base plane q0 + 4-bit fine plane q1."""
    arr = np.asarray(x, dtype=np.float64)
    d = arr.shape[-1]
    if d % 32 != 0:
        raise ValueError(f"d={d} must be a multiple of 32")
    n_blk = d // 32
    z_H = fwht32(arr).reshape(*arr.shape[:-1], n_blk, 32)

    max_abs = np.max(np.abs(z_H), axis=-1)  # (..., n_blk)
    theta_f = np.maximum(2.0 ** -14, max_abs / (8.0 - 1.0 / 16.0))
    theta_fp16 = theta_f.astype(np.float16)
    theta = theta_fp16.astype(np.float64)

    u = z_H / theta[..., None]
    q0 = np.clip(np.floor(u + 8.0), 0, 15).astype(np.uint8)
    b0 = q0.astype(np.float64) - 7.5
    q1 = np.clip(np.floor(16.0 * (u - b0) + 8.0), 0, 15).astype(np.uint8)
    return theta_fp16, q0, q1


def unpack_h32_planes(
    theta_fp16: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray | None = None,
    eps: np.ndarray | int = 0,
    apply_inverse_h32: bool = True,
) -> np.ndarray:
    """Decode H32 bit-planes back to R^d (or stay in Hadamard domain if apply_inverse_h32=False)."""
    theta = theta_fp16.astype(np.float64)
    b0 = q0.astype(np.float64) - 7.5
    if q1 is not None:
        eps_arr = np.asarray(eps, dtype=np.float64)
        while eps_arr.ndim < b0.ndim:
            eps_arr = eps_arr[..., None]
        b1 = q1.astype(np.float64) - 7.5
        val_H = theta[..., None] * (b0 + (eps_arr * b1) / 16.0)
    else:
        val_H = theta[..., None] * b0

    out_shape = (*theta.shape[:-1], theta.shape[-1] * 32)
    flat = val_H.reshape(out_shape)
    return fwht32(flat) if apply_inverse_h32 else flat


def pack_h32_q3(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode (..., d) into H32 FP16 block scales + 3-bit mid-riser base plane q3 in [0..7] (for q43 V)."""
    arr = np.asarray(x, dtype=np.float64)
    d = arr.shape[-1]
    n_blk = d // 32
    z_H = fwht32(arr).reshape(*arr.shape[:-1], n_blk, 32)
    max_abs = np.max(np.abs(z_H), axis=-1)
    theta_fp16 = np.maximum(2.0 ** -14, max_abs / 4.0).astype(np.float16)
    theta = theta_fp16.astype(np.float64)
    u = z_H / theta[..., None]
    q3 = np.clip(np.floor(u + 4.0), 0, 7).astype(np.uint8)
    return theta_fp16, q3


def unpack_h32_q3(
    theta_fp16: np.ndarray,
    q3: np.ndarray,
    apply_inverse_h32: bool = True,
) -> np.ndarray:
    theta = theta_fp16.astype(np.float64)
    val_H = theta[..., None] * (q3.astype(np.float64) - 3.5)
    out_shape = (*theta.shape[:-1], theta.shape[-1] * 32)
    flat = val_H.reshape(out_shape)
    return fwht32(flat) if apply_inverse_h32 else flat


def pack_signed_planes(x: np.ndarray, iota: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode exact signed-plane formula Q_eps^S(z) from the v7.1 equation plate."""
    arr = np.asarray(x, dtype=np.float64)
    d = arr.shape[-1]
    n_blk = d // 32
    blk = arr.reshape(*arr.shape[:-1], n_blk, 32)
    theta_fp16 = np.maximum(2.0 ** -14, np.max(np.abs(blk), axis=-1) / 7.0).astype(np.float16)
    theta = theta_fp16.astype(np.float64)
    q = np.rint((16.0 * blk) / theta[..., None]).astype(np.int32)
    q0 = np.floor((q + 8) / 16.0).astype(np.int8)
    q1 = (q - 16 * q0.astype(np.int32)).astype(np.int8)
    return theta_fp16, q0, q1


def unpack_signed_planes(
    theta_fp16: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    eps: np.ndarray | int = 0,
    iota: int = 0,
) -> np.ndarray:
    theta = theta_fp16.astype(np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    while eps_arr.ndim < q0.ndim:
        eps_arr = eps_arr[..., None]
    val = theta[..., None] * (
        q0.astype(np.float64)
        + (eps_arr * q1.astype(np.float64)) / 16.0
        - ((1.0 - eps_arr) * float(iota)) / 32.0
    )
    return val.reshape(*theta.shape[:-1], theta.shape[-1] * 32)


@dataclass(frozen=True)
class H32PlaneCodec:
    """Packed v7.1 H32 sketch-residual bit-planes for archived keys and centered values."""
    mode: str
    v_bar: np.ndarray          # (d,) float64
    k_theta: np.ndarray        # (A, d//32) fp16
    k_q0: np.ndarray           # (A, d//32, 32) uint8
    k_q1: np.ndarray | None    # (A, d//32, 32) uint8 (when chi=1)
    v_theta: np.ndarray        # (A, d//32) fp16
    v_q0: np.ndarray           # (A, d//32, 32) uint8 (4-bit or 3-bit for q43)
    v_q1: np.ndarray | None    # (A, d//32, 32) uint8 (when chi=1)

    @classmethod
    def encode(
        cls,
        F_ord: np.ndarray,
        V_ord: np.ndarray,
        codes_ord: np.ndarray,
        B: np.ndarray,
        mode: str = "planes",
    ) -> "H32PlaneCodec":
        # Sketch residual: R_K = F_i - B c_i
        K_hat = codes_ord.astype(np.float64) @ B.T
        R_K = F_ord - K_hat
        v_bar = V_ord.mean(axis=0)
        R_V = V_ord - v_bar[None, :]

        k_th, k_q0, k_q1 = pack_h32_planes(R_K)
        if mode == "q43":
            v_th, v_q0 = pack_h32_q3(R_V)
            v_q1 = None
            k_q1 = None
        elif mode == "full_q4":
            v_th, v_q0, _ = pack_h32_planes(R_V)
            v_q1 = None
            k_q1 = None
        else:
            v_th, v_q0, v_q1 = pack_h32_planes(R_V)

        return cls(
            mode=mode, v_bar=v_bar,
            k_theta=k_th, k_q0=k_q0, k_q1=k_q1,
            v_theta=v_th, v_q0=v_q0, v_q1=v_q1,
        )

    def decode_rows(
        self,
        pos: np.ndarray,
        codes_ord: np.ndarray,
        B: np.ndarray,
        mu: np.ndarray,
        eps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct k_tilde and v_tilde for selected tree-ordered positions."""
        k_res = unpack_h32_planes(
            self.k_theta[pos],
            self.k_q0[pos],
            None if self.k_q1 is None else self.k_q1[pos],
            eps=eps,
            apply_inverse_h32=True,
        )
        k_tilde = mu[None, :] + codes_ord[pos].astype(np.float64) @ B.T + k_res
        if self.mode == "q43":
            v_res = unpack_h32_q3(self.v_theta[pos], self.v_q0[pos], apply_inverse_h32=True)
        else:
            v_res = unpack_h32_planes(
                self.v_theta[pos],
                self.v_q0[pos],
                None if self.v_q1 is None else self.v_q1[pos],
                eps=eps,
                apply_inverse_h32=True,
            )
        v_tilde = self.v_bar[None, :] + v_res
        return k_tilde, v_tilde

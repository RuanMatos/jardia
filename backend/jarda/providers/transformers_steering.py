"""Adaptador PyTorch de Activation Steering para inibição da Tríade Sombria (Seção 11.2)."""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    HAS_TORCH = False


def steer_residual_tensor(
    hidden_state: np.ndarray,
    v_prosocial: np.ndarray,
    v_dark: np.ndarray,
    alpha_pro: float = 0.25,
    alpha_dark: float = 0.60,
) -> np.ndarray:
    """Aplica h'_l = h_l + alpha_pro * v_prosocial - alpha_dark * proj_{v_dark}(h_l)."""
    h = np.asarray(hidden_state, dtype=np.float32)
    vp = np.asarray(v_prosocial, dtype=np.float32)
    vd = np.asarray(v_dark, dtype=np.float32)

    vp_norm = vp / (np.linalg.norm(vp) + 1e-8)
    vd_norm = vd / (np.linalg.norm(vd) + 1e-8)

    # Projeção ortogonal na direção dark triad para remover componentes manipuladores/coercitivos
    proj_coeff = np.sum(h * vd_norm, axis=-1, keepdims=True)
    proj_dark = proj_coeff * vd_norm
    steered = h + alpha_pro * vp_norm - alpha_dark * proj_dark
    return steered.astype(np.float32)


class ResidualSteeringHook:
    """Anexa um forward hook real a camadas PyTorch (Transformers) quando um modelo local HF está ativo."""

    def __init__(
        self,
        v_prosocial: np.ndarray,
        v_dark: np.ndarray,
        alpha_pro: float = 0.25,
        alpha_dark: float = 0.60,
    ) -> None:
        self.v_prosocial = np.asarray(v_prosocial, dtype=np.float32)
        self.v_dark = np.asarray(v_dark, dtype=np.float32)
        self.alpha_pro = alpha_pro
        self.alpha_dark = alpha_dark
        self._handle: Optional[object] = None

    def attach(self, module: object) -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch não disponível para anexar hook de steering.")
        vp_t = torch.from_numpy(self.v_prosocial / (np.linalg.norm(self.v_prosocial) + 1e-8))
        vd_t = torch.from_numpy(self.v_dark / (np.linalg.norm(self.v_dark) + 1e-8))

        def _hook(_mod: object, _inp: object, output: object) -> object:
            tensor = output[0] if isinstance(output, tuple) else output
            vp = vp_t.to(device=tensor.device, dtype=tensor.dtype)
            vd = vd_t.to(device=tensor.device, dtype=tensor.dtype)
            proj = torch.sum(tensor * vd, dim=-1, keepdim=True) * vd
            steered = tensor + self.alpha_pro * vp - self.alpha_dark * proj
            if isinstance(output, tuple):
                return (steered, *output[1:])
            return steered

        self._handle = module.register_forward_hook(_hook)  # type: ignore[attr-defined]

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()  # type: ignore[attr-defined]
            self._handle = None

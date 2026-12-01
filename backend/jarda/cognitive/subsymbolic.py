"""Camada Sub-Simbólica (Seções 5 e 7.2): Embeddings ONNX, ICM Curiosidade, MLP Contexto e XOR de referência."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from fastembed import TextEmbedding  # type: ignore

    HAS_FASTEMBED = True
except ImportError:  # pragma: no cover
    TextEmbedding = None
    HAS_FASTEMBED = False


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class LocalEmbedder:
    """Codificador semântico CPU-first (fastembed ONNX) com fallback determinístico offline."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        dim: int = 384,
        allow_onnx: bool = True,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self.allow_onnx = allow_onnx
        self._onnx_model = None
        self._onnx_attempted = False
        self.mode = "deterministic_hash"

    def _ensure_onnx(self) -> None:
        if self._onnx_attempted or not self.allow_onnx or not HAS_FASTEMBED:
            return
        self._onnx_attempted = True
        try:
            self._onnx_model = TextEmbedding(model_name=self.model_name)
            self.mode = "fastembed_onnx"
        except Exception:
            self._onnx_model = None
            self.mode = "deterministic_hash"

    def embed(self, text: str) -> np.ndarray:
        self._ensure_onnx()
        if self._onnx_model is not None:
            try:
                vec = next(self._onnx_model.embed([text]))
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                if arr.shape[0] == self.dim:
                    norm = float(np.linalg.norm(arr))
                    return arr / norm if norm > 1e-12 else arr
            except Exception:
                pass
        return self._hash_embed(text)

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        if not texts:
            return []
        self._ensure_onnx()
        if self._onnx_model is not None:
            try:
                out: List[np.ndarray] = []
                for vec in self._onnx_model.embed(texts):
                    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                    norm = float(np.linalg.norm(arr))
                    out.append(arr / norm if norm > 1e-12 else arr)
                if len(out) == len(texts) and out[0].shape[0] == self.dim:
                    return out
            except Exception:
                pass
        return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> np.ndarray:
        """Projeção determinística multi-escala (palavras + trigramas) em R^dim para uso offline."""
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"\s+", " ", text.lower().strip())
        if not cleaned:
            vec[0] = 1.0
            return vec

        tokens = re.findall(r"[a-zà-öø-ÿ0-9_]+", cleaned)
        features: List[Tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            padded = f"^{tok}$"
            for i in range(max(0, len(padded) - 2)):
                features.append((f"c:{padded[i:i+3]}", 1.0))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec


class IntrinsicCuriosityModel:
    """Módulo de Curiosidade Intrínseca ICM (Seção 7.2): erro de predição latente -> Surpresa S(x)."""

    def __init__(self, dim: int = 384, hidden_dim: int = 48, lr: float = 0.08, eta_icm: float = 1.0) -> None:
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.eta_icm = eta_icm
        rng = np.random.default_rng(42)
        self.w1 = rng.normal(0.0, 0.08, size=(dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float32)
        self.w2 = rng.normal(0.0, 0.08, size=(hidden_dim, dim)).astype(np.float32)
        self.b2 = np.zeros((1, dim), dtype=np.float32)
        self.last_state: Optional[np.ndarray] = None
        self.history: List[float] = []

    def step(self, next_embedding: np.ndarray, update: bool = True) -> Tuple[float, float]:
        """Retorna (surprise_s em [0,1], raw_prediction_error)."""
        phi_next = np.asarray(next_embedding, dtype=np.float32).reshape(1, -1)
        if self.last_state is None:
            self.last_state = phi_next.copy()
            return 0.65, 0.5

        phi_curr = self.last_state
        # Forward: prediz phi_next a partir do estado anterior
        h_in = phi_curr @ self.w1 + self.b1
        h_act = np.tanh(h_in)
        pred_next = h_act @ self.w2 + self.b2
        pred_norm = pred_next / (np.linalg.norm(pred_next) + 1e-8)

        diff = pred_norm - phi_next
        raw_err = float(0.5 * self.eta_icm * np.sum(diff * diff))
        # Normaliza erro para S(x) em (0, 1)
        surprise_s = float(max(0.0, min(1.0, math.tanh(raw_err * 0.95))))

        if update:
            # Backprop MSE para reduzir erro quando o mesmo padrão se repete (habituação / tédio)
            grad_out = (pred_next - phi_next) / float(self.dim)
            grad_w2 = h_act.T @ grad_out
            grad_b2 = grad_out
            grad_h = (grad_out @ self.w2.T) * (1.0 - h_act * h_act)
            grad_w1 = phi_curr.T @ grad_h
            grad_b1 = grad_h

            self.w2 -= self.lr * np.clip(grad_w2, -0.5, 0.5)
            self.b2 -= self.lr * np.clip(grad_b2, -0.5, 0.5)
            self.w1 -= self.lr * np.clip(grad_w1, -0.5, 0.5)
            self.b1 -= self.lr * np.clip(grad_b1, -0.5, 0.5)
            self.last_state = phi_next.copy()

        self.history.append(surprise_s)
        if len(self.history) > 100:
            self.history.pop(0)
        return surprise_s, raw_err


class SubSymbolicContextHead:
    """Extrator híbrido (features estruturais + MLP online) para U(x), I(x), Risk, Ambiguity e Hostility."""

    RISK_TERMS = {
        "apagar", "deletar", "delete", "rm -rf", "drop table", "truncate",
        "formatar", "sobrescrever", "overwrite", "reset --hard", "force push",
        "producao", "produção", "production", "senha", "token", "api_key",
        "enviar email", "transferir", "pix", "excluir", "destruir", "irreversivel",
        "irreversível", "executar comando", "kill",
    }
    AMBIGUOUS_TERMS = {
        "isso", "aquilo", "coisa", "algo", "melhora", "arruma", "faz ai", "faz aí",
        "otimiza", "qualquer", "tanto faz", "depende", "ou", "talvez",
    }
    URGENCY_TERMS = {
        "urgente", "agora", "imediato", "rápido", "rapido", "erro crítico",
        "travou", "caiu", "emergência", "emergencia", "asap", "hoje", "já",
    }
    HOSTILITY_TERMS = {
        "inútil", "inutil", "burro", "idiota", "lixo", "merda", "porra", "droga",
        "incompetente", "não presta", "nao presta", "cala a boca", "ridículo",
        "ridiculo", "estúpido", "estupido", "odiei", "péssimo", "pessimo",
    }
    OPPORTUNITY_TERMS = {
        "arquitetura", "planejar", "decidir", "memória", "memoria", "regra",
        "preferência", "preferencia", "sempre", "nunca", "padrão", "padrao",
        "projeto", "banco", "api", "agente",
    }

    def __init__(self) -> None:
        rng = np.random.default_rng(7)
        # 8 features -> 8 ocultos -> 5 saídas [U, I, Risk, Ambiguity, Hostility]
        self.w1 = rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)
        self.b1 = np.zeros((1, 8), dtype=np.float32)
        self.w2 = rng.normal(0.0, 0.15, size=(8, 5)).astype(np.float32)
        self.b2 = np.zeros((1, 5), dtype=np.float32)

    def extract_features(self, text: str) -> Dict[str, float]:
        low = text.lower().strip()
        words = re.findall(r"[a-zà-öø-ÿ0-9_\-]+", low)
        n_words = len(words)

        risk_hits = sum(1 for t in self.RISK_TERMS if t in low)
        amb_hits = sum(1 for t in self.AMBIGUOUS_TERMS if t in words or f" {t} " in f" {low} ")
        urg_hits = sum(1 for t in self.URGENCY_TERMS if t in low)
        host_hits = sum(1 for t in self.HOSTILITY_TERMS if t in low)
        opp_hits = sum(1 for t in self.OPPORTUNITY_TERMS if t in low)

        caps_ratio = sum(1 for c in text if c.isupper()) / max(1, sum(1 for c in text if c.isalpha()))
        excl_density = min(1.0, text.count("!") / 3.0)
        short_vagueness = 1.0 if n_words <= 5 and ("?" in text or amb_hits > 0) else 0.0
        has_choice_or = 1.0 if (" ou " in f" {low} " or " or " in f" {low} ") else 0.0

        heuristic_u = min(1.0, 0.20 + 0.35 * urg_hits + 0.15 * excl_density)
        heuristic_i = min(1.0, 0.25 + 0.20 * risk_hits + 0.20 * opp_hits + min(0.25, n_words / 80.0))
        heuristic_risk = min(1.0, 0.08 + 0.38 * risk_hits + (0.15 if "prod" in low else 0.0))
        heuristic_amb = min(
            1.0,
            0.10
            + 0.26 * amb_hits
            + 0.32 * short_vagueness
            + 0.22 * has_choice_or
            + (0.18 if n_words < 4 else 0.0),
        )
        heuristic_host = min(1.0, 0.02 + 0.36 * host_hits + 0.30 * max(0.0, caps_ratio - 0.35) + 0.18 * excl_density)
        heuristic_opp = min(1.0, 0.15 + 0.25 * opp_hits)

        feat_vec = np.array(
            [[
                heuristic_u,
                heuristic_i,
                heuristic_risk,
                heuristic_amb,
                heuristic_host,
                heuristic_opp,
                min(1.0, n_words / 50.0),
                caps_ratio,
            ]],
            dtype=np.float32,
        )
        h = sigmoid(feat_vec @ self.w1 + self.b1)
        mlp_out = sigmoid(h @ self.w2 + self.b2)[0]

        # Mistura calibrada (80% sinal estrutural explícito + 20% ajuste neural adaptativo)
        return {
            "urgency": float(np.clip(0.80 * heuristic_u + 0.20 * float(mlp_out[0]), 0.0, 1.0)),
            "impact": float(np.clip(0.80 * heuristic_i + 0.20 * float(mlp_out[1]), 0.0, 1.0)),
            "risk": float(np.clip(0.85 * heuristic_risk + 0.15 * float(mlp_out[2]), 0.0, 1.0)),
            "ambiguity": float(np.clip(0.82 * heuristic_amb + 0.18 * float(mlp_out[3]), 0.0, 1.0)),
            "hostility": float(np.clip(0.88 * heuristic_host + 0.12 * float(mlp_out[4]), 0.0, 1.0)),
            "opportunity_cue": float(heuristic_opp),
            "feature_vector": feat_vec.tolist()[0],
        }

    def adapt_from_feedback(self, feature_vector: List[float], target_adjust: np.ndarray, lr: float = 0.05) -> None:
        x = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        y = np.asarray(target_adjust, dtype=np.float32).reshape(1, -1)
        h = sigmoid(x @ self.w1 + self.b1)
        pred = sigmoid(h @ self.w2 + self.b2)
        err = y - pred
        d_out = err * pred * (1.0 - pred)
        d_h = (d_out @ self.w2.T) * h * (1.0 - h)
        self.w2 += lr * (h.T @ d_out)
        self.b2 += lr * np.sum(d_out, axis=0, keepdims=True)
        self.w1 += lr * (x.T @ d_h)
        self.b1 += lr * np.sum(d_h, axis=0, keepdims=True)


class XORReferenceMLP:
    """Implementação de referência da Seção 5.4 (MLP 2-4-1 em NumPy para porta lógica XOR)."""

    @staticmethod
    def train_and_evaluate(epochs: int = 10000, lr: float = 0.5, seed: int = 42) -> Dict[str, object]:
        rng = np.random.default_rng(seed)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
        y = np.array([[0], [1], [1], [0]], dtype=np.float64)

        w_in_hid = rng.uniform(size=(2, 4))
        b_hid = rng.uniform(size=(1, 4))
        w_hid_out = rng.uniform(size=(4, 1))
        b_out = rng.uniform(size=(1, 1))

        def _sig(val: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-val))

        loss_curve: List[Dict[str, float]] = []
        pred = np.zeros_like(y)
        for epoch in range(epochs):
            hid_out = _sig(X @ w_in_hid + b_hid)
            pred = _sig(hid_out @ w_hid_out + b_out)
            err = y - pred
            if epoch % 500 == 0 or epoch == epochs - 1:
                mse = float(np.mean(err ** 2))
                loss_curve.append({"epoch": epoch, "mse": round(mse, 6)})

            d_pred = err * (pred * (1.0 - pred))
            d_hid = (d_pred @ w_hid_out.T) * (hid_out * (1.0 - hid_out))

            w_hid_out += (hid_out.T @ d_pred) * lr
            b_out += np.sum(d_pred, axis=0, keepdims=True) * lr
            w_in_hid += (X.T @ d_hid) * lr
            b_hid += np.sum(d_hid, axis=0, keepdims=True) * lr

        final_mse = float(np.mean((y - pred) ** 2))
        return {
            "inputs": X.tolist(),
            "expected": y.flatten().tolist(),
            "predictions": [round(float(v), 4) for v in pred.flatten()],
            "final_mse": round(final_mse, 6),
            "converged": final_mse < 0.02,
            "loss_curve": loss_curve,
        }

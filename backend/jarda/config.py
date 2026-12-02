"""Configurações operacionais e parâmetros matemáticos calibráveis (Seção 4)."""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BigFiveProfile(BaseModel):
    """Vetor estrutural de personalidade Big Five / OCEAN (Seção 11.1)."""

    openness: float = Field(default=0.75, ge=0.0, le=1.0)
    conscientiousness: float = Field(default=0.90, ge=0.0, le=1.0)
    extraversion: float = Field(default=0.55, ge=0.0, le=1.0)
    agreeableness: float = Field(default=0.85, ge=0.0, le=1.0)
    neuroticism: float = Field(default=0.05, ge=0.0, le=0.20)


class CognitiveParams(BaseModel):
    """Parâmetros calibráveis do motor Visão + Data + Neurônio Digital."""

    # Seção 2.2 - Valência inicial r_i(t_0)
    alpha_1: float = 1.4
    alpha_2: float = 1.2
    alpha_3: float = 1.3
    alpha_4: float = 1.0

    # Seção 2.3 - Ativação e propagação
    theta_act: float = 0.55
    kappa: float = 6.0
    beta_ctx: float = 0.65
    dt_unit_seconds: float = 3600.0
    propagation_hops: int = 2
    propagation_damping: float = 0.55

    # Seção 2.3 - Plasticidade Hebbiana e esquecimento Oja
    eta_plastic: float = 0.12
    lambda_forget: float = 0.02
    eta_syn: float = 0.10
    w_min: float = 0.05
    w_max: float = 1.0

    # Seção 2.4 - Seleção Top-K e inibição lateral
    k_max: int = 7
    mu_conflict: float = 0.35
    tau_sel: float = 0.05

    # Seção 2.5 - Criação combinatória / bissociação
    rho_synth: float = 0.60
    create_threshold: float = 0.22

    # Seção 9.3 - Proveniência / atenuação por salto
    rho_prop: float = 0.85

    # Seção 3.1 - Gatilho de Chamada Prévia Omega(t) e Fadiga F(t)
    theta_call: float = 0.68
    omega_risk: float = 0.35
    omega_amb: float = 0.30
    omega_opp: float = 0.20
    omega_conf: float = 0.25
    omega_fatigue: float = 0.30
    delta_f: float = 0.15
    eta_f: float = 0.25
    tau_risk: float = 0.70
    tau_amb: float = 0.65
    tau_opp: float = 0.75
    tau_risk_critical: float = 0.88
    critical_fatigue_scale: float = 0.15

    # Seção 9.1 - Roteador híbrido C(t)
    theta_api: float = 0.62
    beta_depth: float = 0.30
    beta_multihop: float = 0.25
    beta_uncertainty: float = 0.25
    beta_risk: float = 0.20

    # Seção 9.4 - Cache L1 exato
    tau_exact: float = 0.85

    # Seção 7.2 - Curiosidade intrínseca ICM
    eta_icm: float = 1.0
    boredom_threshold: float = 0.08

    # Autonomia (Seção 12) - Loop de raciocínio autônomo
    autonomous_enabled: bool = True
    autonomous_cycle_interval: float = 60.0
    autonomous_max_actions_per_cycle: int = 3
    autonomous_min_priority_threshold: float = 0.5
    autonomous_web_search_auto_approve: bool = True

    # Seção 11 - Alostase e personalidade
    big_five: BigFiveProfile = Field(default_factory=BigFiveProfile)
    t_base: float = 0.65
    lambda_calm: float = 1.10
    eta_rigor: float = 0.45
    calm_base: float = 0.85
    engagement_base: float = 0.75
    rigor_base: float = 0.80


class Settings(BaseSettings):
    """Configurações de ambiente do servidor Jarda."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Motores de IA
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    ollama_timeout_sec: float = 45.0

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-pro"

    # Embeddings locais ONNX (CPU)
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384

    # Governança e caminhos
    jarda_network_mode: str = "ON_DEMAND_APPROVAL"
    jarda_workspace_allowlist: str = "c:/Users/ruyma/Documents/Jarda"
    jarda_data_dir: str = "c:/Users/ruyma/Documents/Jarda/data"
    jarda_mcp_config: str = "c:/Users/ruyma/Documents/Jarda/jarda_mcp_config.json"

    # Parâmetros cognitivos
    cognitive: CognitiveParams = Field(default_factory=CognitiveParams)

    @property
    def data_path(self) -> Path:
        p = Path(self.jarda_data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def workspace_allowlist(self) -> List[Path]:
        raw = [item.strip() for item in self.jarda_workspace_allowlist.split(",") if item.strip()]
        return [Path(item).resolve() for item in raw]

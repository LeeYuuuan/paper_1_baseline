# config.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal


# =========================
# Seeds / Reproducibility
# =========================
@dataclass
class SeedCfg:
    """
    map_seed:
        Controls ONLY user distribution (fixed map).
        Change it only when you want a different user map.

    exp_seed:
        Controls experiment randomness (env dynamics + RL training).
        Same exp_seed => fully reproducible run, but episodes differ naturally
        as long as we DO NOT reseed RNG on every reset.
    """
    map_seed: int = 42
    exp_seed: int = 43

    # RNG stream offsets derived from exp_seed
    env_dyn_offset: int = 0     # Poisson arrivals
    agent_offset: int = 1       # RL randomness (net init / sampling / etc.)
    eval_offset: int = 2        # optional: evaluation randomness


def derive_seed(base: int, offset: int) -> int:
    """
    Deterministically derive different seeds from the same base seed.

    Note: This is NOT for cryptographic hashing.
          It's just to keep multiple RNG streams independent and organized.
    """
    return int(base) + int(offset) * 1_000_003


# =========================
# Environment config (runtime dynamics)
# =========================
@dataclass
class EnvCfg:
    # World
    world_size: float = 400.0

    # Time model
    step_move_sec: float = 10.0
    step_collect_sec: float = 50.0

    # UAV / coverage
    n_uavs: int = 3
    cov_radius: float = 86.6

    # Traffic (Poisson arrival rate)
    lam: float = 0.5

    # Optional cold start for each episode
    cold_start_dt: float = 60.0

    # Penalties
    oob_penalty: float = 5.0
    oob_penalty_scale: float = 5.0

    # reward weight
    team_max_sum_weight: float = 0.3
    max_before_weight: float = 1.0
    ratio_reward: bool = False
    ratio_weight: float = 10.0



    def validate(self) -> None:
        assert self.world_size > 0
        assert self.step_move_sec >= 0 and self.step_collect_sec >= 0
        assert self.n_uavs > 0
        assert self.cov_radius > 0
        assert self.lam >= 0
        assert self.cold_start_dt >= 0
        assert self.oob_penalty >= 0
        assert self.oob_penalty_scale >= 0
        assert self.team_max_sum_weight >= 0
        assert self.max_before_weight >= 0



# =========================
# Fixed user map generation config
# =========================
@dataclass
class UserGenCfg:
    """
    Controls ONLY the user/sensor spatial distribution.

    This is used once to build a fixed map.
    Users' positions should NOT change across episodes (unless rebuild map).
    """
    n_users: int = 50

    # mixture: clustered + uniform
    cluster_ratio: float = 0.7
    n_clusters: int = 4
    cluster_std: float = 20.0

    def validate(self) -> None:
        assert self.n_users >= 0
        assert 0.0 <= self.cluster_ratio <= 1.0
        assert self.n_clusters > 0
        assert self.cluster_std >= 0


# =========================
# Observation config (state input choices)
# =========================
ObsMode = Literal["lv+uav", "lv+uav+topk"]


@dataclass
class ObsCfg:
    """
    mode:
        - "lv+uav":              [last_visit(all users), uav_pos(flat)]
        - "lv+uav+topk":         above + topK oldest users positions
    """
    mode: ObsMode = "lv+uav+topk"
    topk_oldest: int = 1

    def validate(self) -> None:
        if self.mode == "lv+uav":
            assert self.topk_oldest == 0
        elif self.mode == "lv+uav+topk":
            assert self.topk_oldest >= 1
        else:
            raise ValueError(f"Unknown obs mode: {self.mode}")


# =========================
# Unified experiment config (minimal)
# =========================
@dataclass
class ExpCfg:
    seeds: SeedCfg = field(default_factory=SeedCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    user_gen: UserGenCfg = field(default_factory=UserGenCfg)
    obs: ObsCfg = field(default_factory=ObsCfg)

    def validate(self) -> None:
        self.env.validate()
        self.user_gen.validate()
        self.obs.validate()


# Default single entry (easy to import)
CFG = ExpCfg()

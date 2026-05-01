from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict, Any
import numpy as np

from config import ExpCfg, CFG
from world import Scene
from obs import ObservationBuilder

@dataclass
class MoveResult:
    clipped: np.ndarray          # (M,2) new positions
    oob_mask: np.ndarray         # (M,)
    oob_count: int
    overflow_dist: float
    oob_reward: float

@dataclass
class StepMetrics:
    covered_any: np.ndarray      # (N,) bool
    pkts_before: np.ndarray      # (N,) float32
    max_before: float
    per_uav_max: List[float]     # len=M
    team_max_sum: float

class CollectDataEnv:
    """
    Refactored, structured env:
      step() reads like a pipeline:
        1) move
        2) advance dynamics
        3) compute metrics
        4) clear covered
        5) compute reward
        6) record + obs + info
    """

    def __init__(self, cfg: Optional[ExpCfg] = None):
        self.cfg: ExpCfg = cfg or CFG
        self.cfg.validate()

        self.scene: Optional[Scene] = None
        self.obs_builder = ObservationBuilder(self.cfg)

        # trajectory / logging
        self.traj: List[List[np.ndarray]] = []
        self.hist_max_pkt: List[float] = []
        self.hist_cov_max_pkt: List[float] = []
        self.step_idx: List[int] = []

    # ============================================================
    # Public API
    # ============================================================
    def reset(self, if_seed=False) -> np.ndarray:
        """
        First call:
          - build fixed map once (Scene.build_map_once)
        Every call:
          - reset episode states only (Scene.reset_episode)
        """
        if self.scene is None:
            self.scene = Scene()
            self.scene.build_map_once(self.cfg)  # includes reset_episode
        else:
            self.scene.reset_episode(self.cfg)

        # init traj
        uav_pos = self.scene.uavs_pos()
        self.traj = [[pos.copy()] for pos in uav_pos]

        self.hist_max_pkt = []
        self.hist_cov_max_pkt = []
        self.step_idx = []

        if if_seed:
            self.scene.reset_dyn_rng(self.cfg)

        return self._build_obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        assert self.scene is not None, "Call reset() before step()."

        # 1) move
        move_res = self._move_uavs(action)

        # 2) advance packet dynamics (two phases, same generator)
        self._advance_packets()

        # 3) compute coverage metrics (based on pkts BEFORE clearing)
        metrics = self._compute_metrics()

        # 4) clear covered users
        self._clear_covered(metrics.covered_any)

        # 5) reward
        reward = self._compute_reward(metrics, move_res)

        # 6) record + build obs/info
        obs = self._build_obs()
        self._record_step(metrics)

        info = self._build_info(metrics, move_res, reward)

        done = False
        return obs, float(reward), done, info

    # ============================================================
    # Stage 1: Move
    # ============================================================
    def _move_uavs(self, action: np.ndarray) -> MoveResult:
        assert self.scene is not None

        M = len(self.scene.uavs)
        assert action.shape == (M, 2), f"action shape should be ({M}, 2)"

        dxdy = action.astype(np.float32, copy=True)

        cur_pos = self.scene.uavs_pos().copy()
        proposed = cur_pos + dxdy
        clipped = self._clip_world(proposed.copy())

        oob_mask = (np.abs(proposed - clipped) > 1e-6).any(axis=1)
        oob_count = int(oob_mask.sum())
        overflow_dist = float(np.linalg.norm((proposed - clipped)[oob_mask], axis=1).sum()) if oob_count > 0 else 0.0

        oob_penalty = float(getattr(self.cfg.env, "oob_penalty", 0.0))
        oob_penalty_scale = float(getattr(self.cfg.env, "oob_penalty_scale", 0.0))
        oob_reward = - oob_penalty * oob_count - oob_penalty_scale * overflow_dist

        # apply positions + record trajectory
        for i, uav in enumerate(self.scene.uavs):
            uav.prev_pos = uav.pos.copy()
            uav.pos = clipped[i]
            self.traj[i].append(clipped[i].copy())

        return MoveResult(
            clipped=clipped,
            oob_mask=oob_mask,
            oob_count=oob_count,
            overflow_dist=overflow_dist,
            oob_reward=oob_reward,
        )

    def _clip_world(self, xy: np.ndarray) -> np.ndarray:
        w = float(self.cfg.env.world_size)
        np.clip(xy[:, 0], 0.0, w, out=xy[:, 0])
        np.clip(xy[:, 1], 0.0, w, out=xy[:, 1])
        return xy

    # ============================================================
    # Stage 2: Dynamics
    # ============================================================
    def _advance_packets(self) -> None:
        assert self.scene is not None
        self.scene.update_pkts(float(self.cfg.env.step_move_sec))
        self.scene.update_pkts(float(self.cfg.env.step_collect_sec))

    # ============================================================
    # Stage 3: Compute metrics
    # ============================================================
    def _compute_metrics(self) -> StepMetrics:
        """
        Compute all reward-related metrics using pkts BEFORE clearing.
        Does NOT mutate users' pkts_num.
        """
        assert self.scene is not None

        users = self.scene.users_pos()  # (N,2)
        uavs = self.scene.uavs_pos()    # (M,2)
        M = len(self.scene.uavs)

        if users.shape[0] == 0 or uavs.shape[0] == 0:
            covered_any = np.zeros((users.shape[0],), dtype=bool)
            pkts_before = np.zeros((users.shape[0],), dtype=np.float32)
            return StepMetrics(
                covered_any=covered_any,
                pkts_before=pkts_before,
                max_before=0.0,
                per_uav_max=[0.0 for _ in range(M)],
                team_max_sum=0.0,
            )

        r2 = float(self.cfg.env.cov_radius) ** 2
        diff = users[:, None, :] - uavs[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)      # (N,M)
        covered_mask = (dist2 <= r2)              # (N,M)
        covered_any = covered_mask.any(axis=1)    # (N,)

        pkts_before = self.scene.pkts_num_array().astype(np.float32)  # (N,)
        max_before = float(pkts_before.max()) if pkts_before.size > 0 else 0.0

        if not covered_any.any():
            return StepMetrics(
                covered_any=covered_any,
                pkts_before=pkts_before,
                max_before=max_before,
                per_uav_max=[0.0 for _ in range(M)],
                team_max_sum=0.0,
            )

        # For each covered user, assign to nearest UAV among covering ones
        dist2_masked = np.where(covered_mask, dist2, np.inf)  # non-covering -> inf
        owner = dist2_masked.argmin(axis=1)                   # (N,)

        covered_idx = np.nonzero(covered_any)[0]
        owners_cov = owner[covered_any]                       # (K,)

        per_uav_max: List[float] = []
        for j in range(M):
            idx_j = covered_idx[owners_cov == j]
            per_uav_max.append(float(pkts_before[idx_j].max()) if idx_j.size > 0 else 0.0)

        team_max_sum = float(np.sum(per_uav_max))

        return StepMetrics(
            covered_any=covered_any,
            pkts_before=pkts_before,
            max_before=max_before,
            per_uav_max=per_uav_max,
            team_max_sum=team_max_sum,
        )

    # ============================================================
    # Stage 4: Clear covered
    # ============================================================
    def _clear_covered(self, covered_any: np.ndarray) -> None:
        """
        Mutate users: clear pkts_num and reset last_visit for covered users.
        """
        assert self.scene is not None
        if covered_any.size == 0 or not covered_any.any():
            return

        idxs = np.nonzero(covered_any)[0]
        for idx in idxs:
            u = self.scene.users[int(idx)]
            u.pkts_num = 0
            u.last_visit = 0.0

    # ============================================================
    # Stage 5: Reward
    # ============================================================
    def _compute_reward(self, metrics: StepMetrics, move_res: MoveResult) -> float:
        """
        Keep your original reward math:
            reward = team_max_sum - global_max_before + oob_reward
        """
        if not self.cfg.env.ratio_reward:
            return float(self.cfg.env.team_max_sum_weight * metrics.team_max_sum - self.cfg.env.max_before_weight * metrics.max_before + move_res.oob_reward)
        else:
            ratio = (self.cfg.env.ratio_weight * metrics.team_max_sum /  metrics.max_before) if metrics.max_before > 1e-6 else 0.0
            return float(self.cfg.env.team_max_sum_weight * ratio - self.cfg.env.max_before_weight * metrics.max_before + move_res.oob_reward)
    # ============================================================
    # Stage 6: Logging / obs / info
    # ============================================================
    def _build_obs(self) -> np.ndarray:
        assert self.scene is not None
        return self.obs_builder.build(self.scene)

    def _record_step(self, metrics: StepMetrics) -> None:
        assert self.scene is not None

        step_id = len(self.step_idx)
        self.step_idx.append(step_id)

        cur_all_pkts = self.scene.pkts_num_array().astype(np.float32)
        self.hist_max_pkt.append(float(cur_all_pkts.max()) if cur_all_pkts.size > 0 else 0.0)

        # "covered max before collection" in your old logic = max(per_uav_max)
        self.hist_cov_max_pkt.append(float(max(metrics.per_uav_max)) if metrics.per_uav_max else 0.0)

    def _build_info(self, metrics: StepMetrics, move_res: MoveResult, reward: float) -> Dict[str, Any]:
        assert self.scene is not None

        return {
            "time": float(self.scene.now),
            "covered_count": int(metrics.covered_any.sum()) if metrics.covered_any.size > 0 else 0,
            "max_before": float(metrics.max_before),
            "per_uav_max_pre_clear": metrics.per_uav_max,
            "team_max_sum_pre_clear": float(metrics.team_max_sum),
            "oob_count": int(move_res.oob_count),
            "oob_overflow_dist": float(move_res.overflow_dist),
            "oob_penalty": float(move_res.oob_reward),
            "reward_final": float(reward),
        }

    # ============================================================
    # Render (unchanged from your style, just references cfg/env)
    # ============================================================
    # def render(self, show: bool = True, save_path: Optional[str] = None):
    #     if self.scene is None:
    #         print("Call reset() first.")
    #         return

    #     import os
    #     import matplotlib.pyplot as plt

    #     plt.rcParams.update({
    #         "font.size": 11,
    #         "axes.titlesize": 16,
    #         "axes.labelsize": 12,
    #         "xtick.labelsize": 10,
    #         "ytick.labelsize": 10,
    #         "legend.fontsize": 11,
    #         "figure.dpi": 300,
    #     })

    #     users = self.scene.users_pos()
    #     uavs = self.scene.uavs_pos()
    #     w = float(self.cfg.env.world_size)

    #     cmap = plt.get_cmap("tab10")
    #     colors = [cmap(i % 10) for i in range(10)]

    #     def _resolve_save_paths(path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    #         if path is None:
    #             return None, None
    #         if os.path.isdir(path):
    #             return (os.path.join(path, "uav_traj.png"),
    #                     os.path.join(path, "per_step_max_packet.png"))
    #         root, ext = os.path.splitext(path)
    #         if ext == "":
    #             return f"{path}_traj.png", f"{path}_pkts.png"
    #         return f"{root}_traj{ext}", f"{root}_pkts{ext}"

    #     save_traj, save_pkts = _resolve_save_paths(save_path)

    #     # Figure 1
    #     fig1, ax1 = plt.subplots(figsize=(6.4, 6.4))
    #     ax1.set_title("UAV trajectories & coverage")
    #     ax1.set_xlim(0, w)
    #     ax1.set_ylim(0, w)
    #     ax1.set_aspect("equal", adjustable="box")
    #     ax1.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)

    #     if len(users) > 0:
    #         ax1.scatter(users[:, 0], users[:, 1], s=14, c="#9aa0a6", alpha=0.75, label="Users", zorder=1)

    #     for i in range(len(uavs)):
    #         c = colors[i]
    #         traj_i = np.asarray(self.traj[i], dtype=np.float32) if len(self.traj[i]) > 0 else None

    #         if traj_i is not None and len(traj_i) > 1:
    #             for (x, y) in traj_i[:-1:2]:
    #                 ax1.add_patch(plt.Circle((x, y), float(self.cfg.env.cov_radius), color=c, alpha=0.05, linewidth=0))

    #             ax1.plot(traj_i[:, 0], traj_i[:, 1], "-", lw=2.2, color=c, alpha=0.9, zorder=3)
    #             ax1.plot(traj_i[:, 0], traj_i[:, 1], "o", ms=4.0, color=c, alpha=0.9, zorder=4)

    #         ax1.scatter(uavs[i, 0], uavs[i, 1], s=90, color=c, edgecolors="k", lw=0.8,
    #                     label=f"UAV{i}", zorder=5)
    #         ax1.add_patch(plt.Circle((uavs[i, 0], uavs[i, 1]), float(self.cfg.env.cov_radius),
    #                                  ec=c, fc=c, alpha=0.16, lw=1.2))

    #     ax1.legend(loc="lower right", framealpha=0.9)
    #     fig1.tight_layout(pad=0.6)

    #     if save_traj:
    #         fig1.savefig(save_traj, dpi=300, bbox_inches="tight")

    #     # Figure 2
    #     fig2, ax2 = plt.subplots(figsize=(7.8, 3.2))
    #     ax2.set_title("Per-step max packet")

    #     n = min(len(self.hist_max_pkt), len(self.hist_cov_max_pkt))
    #     steps = np.arange(n)
    #     env_max = np.asarray(self.hist_max_pkt[:n], dtype=np.float32)
    #     cov_max = np.asarray(self.hist_cov_max_pkt[:n], dtype=np.float32)

    #     width = 0.42
    #     ax2.bar(steps - width / 2, env_max, width=width, label="env max", alpha=0.95)
    #     ax2.bar(steps + width / 2, cov_max, width=width, label="covered max", alpha=0.95)

    #     ax2.set_xlabel("step")
    #     ax2.set_ylabel("packets")
    #     ax2.grid(True, axis="y", alpha=0.25, linestyle="--", lw=0.7)

    #     if n > 0:
    #         interval = max(1, n // 10)
    #         ax2.set_xticks(steps[::interval])
    #         ax2.set_xlim(-0.5, n - 0.5)

    #     ax2.legend(loc="upper left", framealpha=0.9)
    #     fig2.tight_layout(pad=0.6)

    #     if save_pkts:
    #         fig2.savefig(save_pkts, dpi=300, bbox_inches="tight")

    #     if show:
    #         import matplotlib.pyplot as plt
    #         plt.show()
    #     else:
    #         import matplotlib.pyplot as plt
    #         plt.close(fig1)
    #         plt.close(fig2)
    # from typing import Optional, Tuple

    # def render(
    #     self,
    #     show: bool = True,
    #     save_path: Optional[str] = None,
    #     preset: str = "ob",  # "ob"(default) or "paper"
    #     dpi: Optional[int] = None,
    #     figsize_traj: Optional[Tuple[float, float]] = None,
    #     figsize_pkts: Optional[Tuple[float, float]] = None,
    # ):
    #     if self.scene is None:
    #         print("Call reset() first.")
    #         return

    #     import os
    #     import numpy as np
    #     import matplotlib.pyplot as plt

    #     preset = (preset or "ob").lower().strip()
    #     if preset not in ("ob", "paper"):
    #         raise ValueError(f"preset must be 'ob' or 'paper', got: {preset}")

    #     # -------------------------
    #     # Style presets
    #     # -------------------------
    #     if preset == "paper":
    #         rc = {
    #             "font.size": 11,
    #             "axes.titlesize": 16,
    #             "axes.labelsize": 12,
    #             "xtick.labelsize": 10,
    #             "ytick.labelsize": 10,
    #             "legend.fontsize": 11,
    #             "figure.dpi": 300,
    #         }
    #         default_traj = (6.4, 6.4)
    #         default_pkts = (7.8, 3.2)
    #         default_dpi = 300
    #     else:
    #         # ob/debug: lighter + smaller for VSCode notebook output
    #         rc = {
    #             "font.size": 9,
    #             "axes.titlesize": 12,
    #             "axes.labelsize": 10,
    #             "xtick.labelsize": 8,
    #             "ytick.labelsize": 8,
    #             "legend.fontsize": 9,
    #             "figure.dpi": 140,
    #         }
    #         default_traj = (4.8, 4.8)
    #         default_pkts = (6.4, 2.6)
    #         default_dpi = 160

    #     plt.rcParams.update(rc)

    #     # Manual overrides
    #     if dpi is None:
    #         dpi = default_dpi
    #     if figsize_traj is None:
    #         figsize_traj = default_traj
    #     if figsize_pkts is None:
    #         figsize_pkts = default_pkts

    #     users = self.scene.users_pos()
    #     uavs = self.scene.uavs_pos()
    #     w = float(self.cfg.env.world_size)

    #     cmap = plt.get_cmap("tab10")
    #     colors = [cmap(i % 10) for i in range(len(uavs))]

    #     def _resolve_save_paths(path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    #         if path is None:
    #             return None, None
    #         if os.path.isdir(path):
    #             return (
    #                 os.path.join(path, "uav_traj.png"),
    #                 os.path.join(path, "per_step_max_packet.png"),
    #             )
    #         root, ext = os.path.splitext(path)
    #         if ext == "":
    #             return f"{path}_traj.png", f"{path}_pkts.png"
    #         return f"{root}_traj{ext}", f"{root}_pkts{ext}"

    #     save_traj, save_pkts = _resolve_save_paths(save_path)

    #     # Helper drawers (so we can reuse for combined vs separate)
    #     def _draw_traj(ax):
    #         ax.set_title("UAV trajectories & coverage")
    #         ax.set_xlim(0, w)
    #         ax.set_ylim(0, w)
    #         ax.set_aspect("equal", adjustable="box")
    #         ax.grid(True, alpha=0.22 if preset == "ob" else 0.25, linestyle="--", linewidth=0.6)

    #         if len(users) > 0:
    #             ax.scatter(
    #                 users[:, 0], users[:, 1],
    #                 s=10 if preset == "ob" else 14,
    #                 c="#9aa0a6",
    #                 alpha=0.70 if preset == "ob" else 0.75,
    #                 label="Users",
    #                 zorder=1,
    #             )

    #         for i in range(len(uavs)):
    #             c = colors[i]
    #             traj_i = np.asarray(self.traj[i], dtype=np.float32) if len(self.traj[i]) > 0 else None

    #             if traj_i is not None and len(traj_i) > 1:
    #                 disc_alpha = 0.035 if preset == "ob" else 0.05
    #                 for (x, y) in traj_i[:-1:2]:
    #                     ax.add_patch(
    #                         plt.Circle(
    #                             (x, y),
    #                             float(self.cfg.env.cov_radius),
    #                             color=c,
    #                             alpha=disc_alpha,
    #                             linewidth=0,
    #                         )
    #                     )

    #                 ax.plot(traj_i[:, 0], traj_i[:, 1], "-", lw=1.6 if preset == "ob" else 2.2,
    #                         color=c, alpha=0.9, zorder=3)
    #                 ax.plot(traj_i[:, 0], traj_i[:, 1], "o", ms=3.0 if preset == "ob" else 4.0,
    #                         color=c, alpha=0.9, zorder=4)

    #             ax.scatter(
    #                 uavs[i, 0], uavs[i, 1],
    #                 s=70 if preset == "ob" else 90,
    #                 color=c,
    #                 edgecolors="k",
    #                 lw=0.6 if preset == "ob" else 0.8,
    #                 label=f"UAV{i}",
    #                 zorder=5,
    #             )
    #             ax.add_patch(
    #                 plt.Circle(
    #                     (uavs[i, 0], uavs[i, 1]),
    #                     float(self.cfg.env.cov_radius),
    #                     ec=c,
    #                     fc=c,
    #                     alpha=0.14 if preset == "ob" else 0.16,
    #                     lw=1.0 if preset == "ob" else 1.2,
    #                 )
    #             )

    #         ax.legend(loc="lower right", framealpha=0.9)

    #     def _draw_pkts(ax):
    #         ax.set_title("Per-step max packet")

    #         n = min(len(self.hist_max_pkt), len(self.hist_cov_max_pkt))
    #         steps = np.arange(n)
    #         env_max = np.asarray(self.hist_max_pkt[:n], dtype=np.float32)
    #         cov_max = np.asarray(self.hist_cov_max_pkt[:n], dtype=np.float32)

    #         width = 0.42
    #         ax.bar(steps - width / 2, env_max, width=width, label="env max", alpha=0.95)
    #         ax.bar(steps + width / 2, cov_max, width=width, label="covered max", alpha=0.95)

    #         ax.set_xlabel("step")
    #         ax.set_ylabel("packets")
    #         ax.grid(True, axis="y", alpha=0.22 if preset == "ob" else 0.25, linestyle="--", lw=0.7)

    #         if n > 0:
    #             interval = max(1, n // (8 if preset == "ob" else 10))
    #             ax.set_xticks(steps[::interval])
    #             ax.set_xlim(-0.5, n - 0.5)

    #         ax.legend(loc="upper left", framealpha=0.9)

    #     # ============================================================
    #     # Display behavior:
    #     # - ob + no save_path => show in one row (1x2) for VSCode
    #     # - otherwise => keep separate figures (better for saving/paper)
    #     # ============================================================
    #     ob_one_row = (preset == "ob") and (save_path is None)

    #     if ob_one_row:
    #         # One combined figure for display
    #         fig, (ax1, ax2) = plt.subplots(
    #             1, 2,
    #             figsize=(10.2, 4.2),  # tune if you want smaller: e.g., (9.2, 3.8)
    #             dpi=dpi,
    #         )
    #         _draw_traj(ax1)
    #         _draw_pkts(ax2)
    #         fig.tight_layout(pad=0.4)

    #         if show:
    #             plt.show()
    #         else:
    #             plt.close(fig)

    #     else:
    #         # Separate figures (paper-friendly and save-friendly)
    #         fig1, ax1 = plt.subplots(figsize=figsize_traj, dpi=dpi)
    #         _draw_traj(ax1)
    #         fig1.tight_layout(pad=0.6 if preset == "paper" else 0.4)
    #         if save_traj:
    #             fig1.savefig(save_traj, dpi=dpi, bbox_inches="tight")

    #         fig2, ax2 = plt.subplots(figsize=figsize_pkts, dpi=dpi)
    #         _draw_pkts(ax2)
    #         fig2.tight_layout(pad=0.6 if preset == "paper" else 0.4)
    #         if save_pkts:
    #             fig2.savefig(save_pkts, dpi=dpi, bbox_inches="tight")

    #         if show:
    #             plt.show()
    #         else:
    #             plt.close(fig1)
    #             plt.close(fig2)


    # def render(self, show: bool = True, save_path: Optional[str] = None):
    #     """
    #     Left: sensor points + UAV positions + coverage circles + trajectories + historical coverage (transparent)
    #     Right: bar plot (x=slot), two series:
    #         1) env max(pkt) (post-clear)
    #         2) covered max(pkt) (pre-clear)
    #     """
    #     if self.scene is None:
    #         print("Call reset() first.")
    #         return

    #     import matplotlib.pyplot as plt

    #     users = self.scene.users_pos()
    #     uavs = self.scene.uavs_pos()
    #     w = self.cfg.world_size

    #     cmap = plt.get_cmap("tab10")
    #     colors = [cmap(i % 10) for i in range(10)]

    #     # Make left panel larger than right panel
    #     fig = plt.figure(figsize=(14, 6))
    #     gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.90])
    #     ax1 = fig.add_subplot(gs[0, 0])
    #     ax2 = fig.add_subplot(gs[0, 1])

    #     # ---- spacing control (wspace) ----
    #     # was wspace=0.30 -> make it slightly smaller
    #     fig.subplots_adjust(left=0.06, right=0.99, bottom=0.12, top=0.86, wspace=0)

    #     tick_fs = 20
    #     label_fs = 24
    #     title_fs = 24

    #     # ---------------- Left plot ----------------
    #     ax1.set_title("Sensor Distribution and\nUAV coverage & Trajectories", fontsize=title_fs, pad=10)
    #     ax1.set_xlim(0, w)
    #     ax1.set_ylim(0, w)
    #     ax1.set_aspect('equal')
    #     ax1.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    #     ax1.tick_params(axis="both", which="major", labelsize=tick_fs)

    #     if len(users) > 0:
    #         ax1.scatter(users[:, 0], users[:, 1], s=10, c="black", label="Sensors", alpha=0.8)

    #     for i in range(len(uavs)):
    #         c = colors[i]
    #         traj_i = np.asarray(self.traj[i], dtype=np.float32) if len(self.traj[i]) > 0 else None

    #         if traj_i is not None and len(traj_i) > 0:
    #             for (x, y) in traj_i[:-1]:
    #                 circ_hist = plt.Circle((x, y), radius=self.cfg.cov_radius,
    #                                     color=c, fill=True, alpha=0.05, linewidth=0)
    #                 ax1.add_patch(circ_hist)

    #         if traj_i is not None and len(traj_i) > 1:
    #             ax1.plot(traj_i[:, 0], traj_i[:, 1], '-', linewidth=1.5, color=c, alpha=0.9)
    #             ax1.plot(traj_i[:, 0], traj_i[:, 1], 'o', markersize=3.5, color=c, alpha=0.9)

    #         ax1.scatter([uavs[i, 0]], [uavs[i, 1]], s=60, color=c, edgecolors='k',
    #                     linewidths=0.8, label=f"UAV{i}")

    #         circ_final = plt.Circle((uavs[i, 0], uavs[i, 1]), radius=self.cfg.cov_radius,
    #                                 edgecolor=c, facecolor=c, alpha=0.25, linewidth=1.2)
    #         ax1.add_patch(circ_final)

    #     ax1.legend(loc="upper right", fontsize=18)

    #     # ---------------- Right plot ----------------
    #     ax2.set_title("slot-wise max backlog /nvs. max covered packets", fontsize=title_fs, pad=10)

    #     steps = np.arange(len(self.step_idx))
    #     width = 0.4
    #     ax2.bar(steps - width/2, self.hist_max_pkt, width=width,
    #             label="max backlog")
    #     ax2.bar(steps + width/2, self.hist_cov_max_pkt, width=width,
    #             label="max covered packets")

    #     ax2.set_xlabel("slots", fontsize=label_fs)
    #     ax2.set_ylabel("packets", fontsize=label_fs)
    #     ax2.tick_params(axis="both", which="major", labelsize=tick_fs)
    #     ax2.grid(True, axis='y', alpha=0.25, linestyle='--', linewidth=0.5)

    #     # ---- legend slightly bigger (was 14) ----
    #     ax2.legend(loc="upper left", fontsize=18, framealpha=0.9)

    #     if save_path:
    #         fig.savefig(save_path, dpi=150)
    #     if show:
    #         plt.show()
    #     else:
    #         plt.close(fig)


    from typing import Optional, Tuple

    def render(
        self,
        show: bool = True,
        save_path: Optional[str] = None,
        preset: str = "paper",   # "ob" or "paper"
        dpi: Optional[int] = None,
        figsize_traj: Optional[Tuple[float, float]] = None,
        figsize_pkts: Optional[Tuple[float, float]] = None,
    ):
        """
        Left:
            Sensor points + UAV positions + coverage circles + trajectories
            + historical coverage discs
        Right:
            Slot-wise bar plot:
                1) max backlog
                2) max covered packets
        Always render as one combined 1x2 figure.
        """
        if self.scene is None:
            print("Call reset() first.")
            return

        import os
        import numpy as np
        import matplotlib.pyplot as plt

        preset = (preset or "paper").lower().strip()
        if preset not in ("ob", "paper"):
            raise ValueError(f"preset must be 'ob' or 'paper', got: {preset}")

        # =========================================================
        # Style presets
        # =========================================================
        if preset == "paper":
            rc = {
                "font.size": 16,
                "axes.titlesize": 24,
                "axes.labelsize": 24,
                "xtick.labelsize": 20,
                "ytick.labelsize": 20,
                "legend.fontsize": 18,
                "figure.dpi": 200,
            }
            default_figsize = (14, 6)
            default_dpi = 200
            tick_fs = 20
            label_fs = 24
            title_fs = 24
            traj_linewidth = 1.5
            traj_markersize = 3.5
            uav_scatter_size = 60
            user_scatter_size = 10
            hist_alpha = 0.05
            final_cov_alpha = 0.25
            legend_loc_left = "lower left"#"center left"
            legend_loc_right = "upper left"
        else:
            rc = {
                "font.size": 10,
                "axes.titlesize": 14,
                "axes.labelsize": 12,
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
                "legend.fontsize": 10,
                "figure.dpi": 140,
            }
            default_figsize = (10.5, 4.4)
            default_dpi = 160
            tick_fs = 10
            label_fs = 12
            title_fs = 14
            traj_linewidth = 1.2
            traj_markersize = 2.8
            uav_scatter_size = 45
            user_scatter_size = 8
            hist_alpha = 0.04
            final_cov_alpha = 0.22
            legend_loc_left = "upper right"
            legend_loc_right = "upper left"

        plt.rcParams.update(rc)

        if dpi is None:
            dpi = default_dpi

        users = self.scene.users_pos()
        uavs = self.scene.uavs_pos()
        w = float(self.cfg.env.world_size)

        cmap = plt.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(max(10, len(uavs)))]

        # =========================================================
        # Save path handling
        # =========================================================
        save_combined = None
        if save_path is not None:
            if os.path.isdir(save_path):
                save_combined = os.path.join(save_path, "uav_case_display.png")
            else:
                root, ext = os.path.splitext(save_path)
                if ext == "":
                    save_combined = f"{save_path}.png"
                else:
                    save_combined = save_path

        # =========================================================
        # Create combined figure
        # =========================================================
        fig = plt.figure(figsize=default_figsize, dpi=dpi)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.90])
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        fig.subplots_adjust(
            left=0.06,
            right=0.99,
            bottom=0.12,
            top=0.86,
            wspace=0.02 if preset == "paper" else 0.08
        )

        # =========================================================
        # Left panel: trajectory + coverage
        # =========================================================
        ax1.set_title("Sensor Distribution and\nUAV coverage & Trajectories", fontsize=title_fs, pad=10)
        ax1.set_xlim(0, w)
        ax1.set_ylim(0, w)
        ax1.set_aspect("equal", adjustable="box")
        ax1.grid(True, alpha=0.25, linestyle="--", linewidth=0.5)
        ax1.tick_params(axis="both", which="major", labelsize=tick_fs)



        for i in range(len(uavs)):
            c = colors[i]
            traj_i = np.asarray(self.traj[i], dtype=np.float32) if len(self.traj[i]) > 0 else None

            # Historical transparent coverage discs
            if traj_i is not None and len(traj_i) > 0:
                for (x, y) in traj_i[:-1]:
                    circ_hist = plt.Circle(
                        (x, y),
                        radius=float(self.cfg.env.cov_radius),
                        color=c,
                        fill=True,
                        alpha=hist_alpha,
                        linewidth=0,
                    )
                    ax1.add_patch(circ_hist)

            # Trajectory line + points
            if traj_i is not None and len(traj_i) > 1:
                ax1.plot(
                    traj_i[:, 0],
                    traj_i[:, 1],
                    "-",
                    linewidth=traj_linewidth,
                    color=c,
                    alpha=0.9,
                    zorder=3,
                )
                ax1.plot(
                    traj_i[:, 0],
                    traj_i[:, 1],
                    "o",
                    markersize=traj_markersize,
                    color=c,
                    alpha=0.9,
                    zorder=4,
                )

            # Final UAV location
            ax1.scatter(
                [uavs[i, 0]],
                [uavs[i, 1]],
                s=uav_scatter_size,
                color=c,
                edgecolors="k",
                linewidths=0.8,
                label=f"UAV{i}",
                zorder=5,
            )

            # Final coverage circle
            circ_final = plt.Circle(
                (uavs[i, 0], uavs[i, 1]),
                radius=float(self.cfg.env.cov_radius),
                edgecolor=c,
                facecolor=c,
                alpha=final_cov_alpha,
                linewidth=1.2,
            )
            ax1.add_patch(circ_final)
        if len(users) > 0:
            ax1.scatter(
                users[:, 0],
                users[:, 1],
                s=user_scatter_size,
                c="black",
                label="Sensors",
                alpha=0.8,
                zorder=1,
            )
        ax1.legend(loc=legend_loc_left, fontsize=rc["legend.fontsize"], framealpha=0.5)

        # =========================================================
        # Right panel: slot-wise bars
        # =========================================================
        ax2.set_title("slot-wise max backlog vs.\nmax covered packets", fontsize=title_fs, pad=10)

        n = min(len(self.hist_max_pkt), len(self.hist_cov_max_pkt), len(self.step_idx))
        steps = np.arange(n)
        env_max = np.asarray(self.hist_max_pkt[:n], dtype=np.float32)
        cov_max = np.asarray(self.hist_cov_max_pkt[:n], dtype=np.float32)

        width = 0.4
        ax2.bar(
            steps - width / 2,
            env_max,
            width=width,
            label="max backlog",
            alpha=0.95,
        )
        ax2.bar(
            steps + width / 2,
            cov_max,
            width=width,
            label="max covered packets",
            alpha=0.95,
        )

        ax2.set_xlabel("slots", fontsize=label_fs)
        ax2.set_ylabel("packets", fontsize=label_fs)
        ax2.tick_params(axis="both", which="major", labelsize=tick_fs)
        ax2.grid(True, axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
        ax2.legend(loc=legend_loc_right, fontsize=rc["legend.fontsize"], framealpha=0.9)

        # =========================================================
        # Save / show
        # =========================================================
        if save_combined:
            fig.savefig(save_combined, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)   
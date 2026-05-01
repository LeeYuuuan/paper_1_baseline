# agent_ppo.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import os
import csv
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import CollectDataEnv
from config import ExpCfg, CFG
from nets import GaussianActor, ActionSpec
from agent_sac import get_device, seed_everything


class ValueNet(nn.Module):
    """State-value network V(s) for PPO."""

    def __init__(self, obs_dim: int, hidden: int = 256, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


@dataclass
class PPOConfig:
    # PPO / GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.001
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = None

    # Optimization
    lr_actor: float = 1e-4
    lr_critic: float = 1e-4
    ppo_epochs: int = 5
    minibatch_size: int = 256

    # PPO collects this many transitions before each update.
    rollout_len: int = 1000

    # Network
    hidden: int = 256
    dropout_p: float = 0.0

    # Tanh-squashed env action range.
    # action = tanh(mu + std * eps) * scale + bias
    act_low: float = -50.0
    act_high: float = 50.0

    # return-to-airship helper, matching your lower-level baselines.
    return_every: int = 10

    # If True, draw a broken line at artificial return-to-airship resets.
    # This only affects rendering, not dynamics.
    break_traj_on_return: bool = True

    # Internal reward scaling for PPO only. Logged TrainR/EvalR remain raw env rewards.
    reward_scale: float = 1e-3
    normalize_adv: bool = True
    normalize_returns: bool = False
    adv_clip: Optional[float] = 10.0
    return_clip: Optional[float] = 300.0
    value_clip_range: Optional[float] = 10.0

    # PPO ratio safety.
    log_ratio_clip: float = 10.0

    # Tanh Gaussian std settings in pre-tanh latent space.
    # These are deliberately much lower than log_std_max=1.0 to prevent saturation.
    init_log_std: float = -0.7       # std ~= 0.50, initial action std near 15 when act_high=30
    log_std_min: float = -3.0        # std ~= 0.05
    log_std_max: float = 1.0         # std <= 1.0

    # Optional deterministic observation normalization by known physical scales.
    normalize_obs: bool = False
    last_visit_scale: float = 6000.0  # 100 slots * 60 seconds by default


class AgentPPO:
    """
    PPO baseline for the lower-level trajectory-planning task.

    This version uses tanh(mean + std * eps):
        z ~ Normal(mu(s), std(s))
        a_unit = tanh(z)
        a_env = scale * a_unit + bias

    Both old_logp and new_logp are computed in the env-action density with:
        log pi(a_env|s) = log N(z|mu,std)
                          - sum log(1 - tanh(z)^2)
                          - act_dim * log(scale)
    """

    def __init__(
        self,
        env_cfg: Optional[ExpCfg] = None,
        ppo_cfg: Optional[PPOConfig] = None,
        device: Optional[str] = None,
        if_seed: bool = False,
    ) -> None:
        self.if_seed = if_seed
        self.env_cfg = env_cfg or CFG
        self.env_cfg.validate()

        self.cfg = ppo_cfg or PPOConfig()
        self.device = torch.device(device) if device is not None else get_device()

        seed_everything(int(self.env_cfg.seeds.exp_seed))

        self.env = CollectDataEnv(self.env_cfg)
        obs0 = self.env.reset()
        self.obs_dim = int(obs0.shape[0])
        self.n_uavs = int(self.env_cfg.env.n_uavs)
        self.act_dim = 2 * self.n_uavs

        self.action_spec = ActionSpec(low=float(self.cfg.act_low), high=float(self.cfg.act_high))

        self.actor = GaussianActor(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden=self.cfg.hidden,
            dropout_p=self.cfg.dropout_p,
            action_spec=self.action_spec,
        ).to(self.device)

        # Important for tanh PPO: avoid initial high-std saturation.
        if hasattr(self.actor, "log_std_head"):
            nn.init.constant_(self.actor.log_std_head.bias, float(self.cfg.init_log_std))
            nn.init.constant_(self.actor.log_std_head.weight, 0.0)

        self.critic = ValueNet(
            obs_dim=self.obs_dim,
            hidden=self.cfg.hidden,
            dropout_p=self.cfg.dropout_p,
        ).to(self.device)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr_critic)

        # Main logs
        self.train_rewards: List[float] = []
        self.eval_rewards: List[float] = []
        self.train_buf_metric: List[float] = []
        self.eval_buf_metric: List[float] = []
        self.infer_buf_metric: List[float] = []

        # PPO-specific logs
        self.actor_losses: List[float] = []
        self.critic_losses: List[float] = []
        self.entropies: List[float] = []
        self.approx_kls: List[float] = []
        self.clipfracs: List[float] = []
        self.action_abs_means: List[float] = []
        self.action_norm_p95s: List[float] = []
        self.log_std_means: List[float] = []
        self.saturation_ratios: List[float] = []

    # ============================================================
    # Observation helpers
    # ============================================================
    def _normalize_obs_np(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).copy()
        if not self.cfg.normalize_obs:
            return obs

        n_users = int(self.env_cfg.user_gen.n_users)
        n_uavs = int(self.env_cfg.env.n_uavs)
        world_size = float(self.env_cfg.env.world_size)
        lv_scale = max(float(self.cfg.last_visit_scale), 1.0)

        # obs layout from obs.py:
        # [last_visit(all users), uav_pos(flat), optional topK_oldest_user_pos(flat)]
        if obs.shape[0] >= n_users:
            obs[:n_users] = obs[:n_users] / lv_scale
        start = n_users
        end = start + 2 * n_uavs
        if obs.shape[0] >= end:
            obs[start:end] = obs[start:end] / world_size
        if obs.shape[0] > end:
            obs[end:] = obs[end:] / world_size
        return obs.astype(np.float32)

    def _normalize_obs_tensor(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.cfg.normalize_obs:
            return obs
        out = obs.clone()
        n_users = int(self.env_cfg.user_gen.n_users)
        n_uavs = int(self.env_cfg.env.n_uavs)
        world_size = float(self.env_cfg.env.world_size)
        lv_scale = max(float(self.cfg.last_visit_scale), 1.0)
        if out.shape[-1] >= n_users:
            out[..., :n_users] = out[..., :n_users] / lv_scale
        start = n_users
        end = start + 2 * n_uavs
        if out.shape[-1] >= end:
            out[..., start:end] = out[..., start:end] / world_size
        if out.shape[-1] > end:
            out[..., end:] = out[..., end:] / world_size
        return out

    # ============================================================
    # Basic helpers
    # ============================================================
    def _reshape_action(self, a_flat: np.ndarray) -> np.ndarray:
        return a_flat.reshape(self.n_uavs, 2)

    def _return_to_airship(self) -> None:
        assert self.env.scene is not None
        air = self.env.scene.airship.pos.astype(np.float32)
        for i, uav in enumerate(self.env.scene.uavs):
            if self.cfg.break_traj_on_return:
                self.env.traj[i].append(np.array([np.nan, np.nan], dtype=np.float32))
            uav.pos[...] = air
            uav.prev_pos[...] = air
            self.env.traj[i].append(uav.pos.copy())

    @staticmethod
    def _stable_tanh_log_det(z: torch.Tensor) -> torch.Tensor:
        # Numerically stable log(1 - tanh(z)^2).
        return 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))

    def _actor_forward(self, obs_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.actor.forward(obs_norm)
        log_std = torch.clamp(log_std, float(self.cfg.log_std_min), float(self.cfg.log_std_max))
        std = torch.exp(log_std)
        return mu, log_std, std

    # ============================================================
    # Tanh Gaussian sampling and logp
    # ============================================================
    def _sample_actions(
        self,
        obs_raw: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return:
            a_env:   env-scale action, shape (B, act_dim)
            logp:    log pi(a_env | s), shape (B,1)
            entropy: pre-squash Gaussian entropy proxy, shape (B,1)
            a_unit:  tanh action in [-1,1], shape (B, act_dim)
        """
        obs = self._normalize_obs_tensor(obs_raw)
        mu, log_std, std = self._actor_forward(obs)

        if deterministic:
            z = mu
        else:
            z = mu + std * torch.randn_like(mu)

        a_unit = torch.tanh(z)
        a_env = a_unit * self.action_spec.scale + self.action_spec.bias

        logp_z = -0.5 * (
            ((z - mu) / (std + 1e-8)).pow(2)
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        )
        logp_z = logp_z.sum(dim=-1, keepdim=True)

        logp_tanh = self._stable_tanh_log_det(z).sum(dim=-1, keepdim=True)
        log_det_linear = self.act_dim * math.log(self.action_spec.scale + 1e-8)
        logp_env = logp_z - logp_tanh - log_det_linear

        entropy = (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=-1, keepdim=True)
        return a_env, logp_env, entropy, a_unit

    def _evaluate_actions(self, obs_raw: torch.Tensor, act_env: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log pi(a_old|s), entropy, log_std, and a_unit for stored env actions."""
        obs = self._normalize_obs_tensor(obs_raw)
        mu, log_std, std = self._actor_forward(obs)

        # env action -> unit action -> pre-tanh action
        a_unit = (act_env - self.action_spec.bias) / (self.action_spec.scale + 1e-8)
        a_unit = torch.clamp(a_unit, -1.0 + 1e-6, 1.0 - 1e-6)
        z = 0.5 * (torch.log1p(a_unit) - torch.log1p(-a_unit))

        logp_z = -0.5 * (
            ((z - mu) / (std + 1e-8)).pow(2)
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        )
        logp_z = logp_z.sum(dim=-1, keepdim=True)

        logp_tanh = self._stable_tanh_log_det(z).sum(dim=-1, keepdim=True)
        log_det_linear = self.act_dim * math.log(self.action_spec.scale + 1e-8)
        logp_env = logp_z - logp_tanh - log_det_linear

        entropy = (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=-1, keepdim=True)
        return logp_env, entropy, log_std, a_unit

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        return_logp_value: bool = False,
    ):
        self.actor.eval()
        self.critic.eval()
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_env, logp, _entropy, _a_unit = self._sample_actions(s, deterministic=deterministic)
        value = self.critic(self._normalize_obs_tensor(s))
        a = a_env.squeeze(0).cpu().numpy().astype(np.float32)
        if return_logp_value:
            return a, float(logp.item()), float(value.item())
        return a

    # ============================================================
    # Rollout / GAE
    # ============================================================
    def _collect_rollout(
        self,
        rollout_len: int,
        episode_horizon: int,
    ) -> Tuple[Dict[str, np.ndarray], float, float, int]:
        rollout_len = int(rollout_len)
        episode_horizon = int(episode_horizon)
        assert rollout_len > 0 and episode_horizon > 0

        obs = self.env.reset(if_seed=self.if_seed)
        completed_ep_returns: List[float] = []
        completed_ep_bufs: List[float] = []
        total_raw_ret = 0.0
        cur_ep_ret = 0.0
        cur_ep_buf_blocks: List[float] = []
        cur_ep_step = 0

        obs_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []
        logp_list: List[float] = []
        val_list: List[float] = []
        rew_list: List[float] = []
        done_list: List[float] = []

        for _ in range(rollout_len):
            a, logp, value = self.select_action(obs, deterministic=False, return_logp_value=True)
            next_obs, r, env_done, info = self.env.step(self._reshape_action(a))

            cur_ep_step += 1
            timeout_done = cur_ep_step >= episode_horizon
            done_flag = bool(env_done) or bool(timeout_done)

            obs_list.append(obs.astype(np.float32))
            act_list.append(a.astype(np.float32))
            logp_list.append(float(logp))
            val_list.append(float(value))
            rew_list.append(float(r))
            done_list.append(1.0 if done_flag else 0.0)

            max_before = float(info.get("max_before", 0.0))
            cur_ep_buf_blocks.append(max_before)
            cur_ep_ret += float(r)
            total_raw_ret += float(r)

            if done_flag:
                completed_ep_returns.append(float(cur_ep_ret))
                completed_ep_bufs.append(float(np.mean(cur_ep_buf_blocks)) if cur_ep_buf_blocks else 0.0)
                obs = self.env.reset(if_seed=self.if_seed)
                cur_ep_ret = 0.0
                cur_ep_buf_blocks = []
                cur_ep_step = 0
                continue

            if cur_ep_step % int(self.cfg.return_every) == 0:
                self._return_to_airship()
                obs = self.env._build_obs()
            else:
                obs = next_obs

        with torch.no_grad():
            s_last = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_value = float(self.critic(self._normalize_obs_tensor(s_last)).item())

        values = np.asarray(val_list + [last_value], dtype=np.float32)
        rewards_raw = np.asarray(rew_list, dtype=np.float32)
        rewards = rewards_raw * float(self.cfg.reward_scale)
        dones = np.asarray(done_list, dtype=np.float32)
        adv, ret = self._compute_gae(rewards, values, dones)

        rollout = {
            "obs": np.asarray(obs_list, dtype=np.float32),
            "act": np.asarray(act_list, dtype=np.float32),
            "old_logp": np.asarray(logp_list, dtype=np.float32).reshape(-1, 1),
            "old_value": np.asarray(val_list, dtype=np.float32).reshape(-1, 1),
            "adv": adv.reshape(-1, 1).astype(np.float32),
            "ret": ret.reshape(-1, 1).astype(np.float32),
        }

        if completed_ep_returns:
            train_ret_log = float(np.mean(completed_ep_returns))
            train_buf_log = float(np.mean(completed_ep_bufs))
        else:
            train_ret_log = float(total_raw_ret)
            train_buf_log = float(np.mean(cur_ep_buf_blocks)) if cur_ep_buf_blocks else 0.0

        return rollout, train_ret_log, train_buf_log, len(completed_ep_returns)

    def _compute_gae(
        self,
        rewards: np.ndarray,
        values_plus_last: np.ndarray,
        dones: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        T = rewards.shape[0]
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            nonterminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.cfg.gamma * values_plus_last[t + 1] * nonterminal - values_plus_last[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + values_plus_last[:-1]
        return adv.astype(np.float32), returns.astype(np.float32)

    # ============================================================
    # PPO update
    # ============================================================
    def update(self, rollout: Dict[str, np.ndarray]) -> Tuple[float, float, float, float, float]:
        obs = torch.as_tensor(rollout["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(rollout["act"], dtype=torch.float32, device=self.device)
        old_logp = torch.as_tensor(rollout["old_logp"], dtype=torch.float32, device=self.device)
        old_value = torch.as_tensor(rollout["old_value"], dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(rollout["adv"], dtype=torch.float32, device=self.device)
        ret = torch.as_tensor(rollout["ret"], dtype=torch.float32, device=self.device)

        if self.cfg.normalize_adv:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        if self.cfg.adv_clip is not None:
            adv = torch.clamp(adv, -float(self.cfg.adv_clip), float(self.cfg.adv_clip))
        if self.cfg.normalize_returns:
            ret = (ret - ret.mean()) / (ret.std(unbiased=False) + 1e-8)
        if self.cfg.return_clip is not None:
            ret = torch.clamp(ret, -float(self.cfg.return_clip), float(self.cfg.return_clip))

        n = obs.shape[0]
        mb_size = min(int(self.cfg.minibatch_size), n)

        actor_loss_log: List[float] = []
        critic_loss_log: List[float] = []
        entropy_log: List[float] = []
        kl_log: List[float] = []
        clipfrac_log: List[float] = []
        logstd_log: List[float] = []
        sat_log: List[float] = []

        self.actor.train()
        self.critic.train()

        stop_update = False
        for _epoch in range(int(self.cfg.ppo_epochs)):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, mb_size):
                mb_idx = idx[start:start + mb_size]
                mb_obs = obs[mb_idx]
                mb_act = act[mb_idx]
                mb_old_logp = old_logp[mb_idx]
                mb_old_value = old_value[mb_idx]
                mb_adv = adv[mb_idx]
                mb_ret = ret[mb_idx]

                new_logp, entropy, log_std, a_unit = self._evaluate_actions(mb_obs, mb_act)
                log_ratio_raw = new_logp - mb_old_logp
                ratio_for_stats = torch.exp(torch.clamp(log_ratio_raw, -20.0, 20.0))
                log_ratio = torch.clamp(log_ratio_raw, -float(self.cfg.log_ratio_clip), float(self.cfg.log_ratio_clip))
                ratio = torch.exp(log_ratio)

                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range) * mb_adv
                actor_loss = -torch.min(unclipped, clipped).mean()

                value = self.critic(self._normalize_obs_tensor(mb_obs))
                if self.cfg.value_clip_range is not None:
                    v_clipped = mb_old_value + torch.clamp(
                        value - mb_old_value,
                        -float(self.cfg.value_clip_range),
                        float(self.cfg.value_clip_range),
                    )
                    v_loss_unclipped = (value - mb_ret).pow(2)
                    v_loss_clipped = (v_clipped - mb_ret).pow(2)
                    critic_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    critic_loss = 0.5 * F.mse_loss(value, mb_ret)

                entropy_mean = entropy.mean()
                total_actor_loss = actor_loss - float(self.cfg.entropy_coef) * entropy_mean
                weighted_critic_loss = float(self.cfg.value_coef) * critic_loss

                if not torch.isfinite(total_actor_loss) or not torch.isfinite(weighted_critic_loss):
                    continue

                self.opt_actor.zero_grad(set_to_none=True)
                total_actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.cfg.max_grad_norm))
                self.opt_actor.step()

                self.opt_critic.zero_grad(set_to_none=True)
                weighted_critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.cfg.max_grad_norm))
                self.opt_critic.step()

                with torch.no_grad():
                    # More stable approximate KL: E[(r - 1) - log r]
                    approx_kl = ((ratio_for_stats - 1.0) - log_ratio_raw).mean()
                    clipfrac = ((ratio_for_stats - 1.0).abs() > float(self.cfg.clip_range)).float().mean()
                    sat_ratio = (a_unit.abs() > 0.95).float().mean()

                actor_loss_log.append(float(actor_loss.item()))
                critic_loss_log.append(float(critic_loss.item()))
                entropy_log.append(float(entropy_mean.item()))
                kl_log.append(float(approx_kl.item()))
                clipfrac_log.append(float(clipfrac.item()))
                logstd_log.append(float(log_std.mean().item()))
                sat_log.append(float(sat_ratio.item()))

                if self.cfg.target_kl is not None and float(approx_kl.item()) > float(self.cfg.target_kl):
                    stop_update = True
                    break
            if stop_update:
                break

        actor_loss_avg = float(np.mean(actor_loss_log)) if actor_loss_log else 0.0
        critic_loss_avg = float(np.mean(critic_loss_log)) if critic_loss_log else 0.0
        entropy_avg = float(np.mean(entropy_log)) if entropy_log else 0.0
        kl_avg = float(np.mean(kl_log)) if kl_log else 0.0
        clipfrac_avg = float(np.mean(clipfrac_log)) if clipfrac_log else 0.0
        logstd_avg = float(np.mean(logstd_log)) if logstd_log else 0.0
        sat_avg = float(np.mean(sat_log)) if sat_log else 0.0

        acts_np = rollout["act"].reshape(-1, self.n_uavs, 2)
        norms_np = np.linalg.norm(acts_np, axis=-1)
        self.action_abs_means.append(float(np.abs(acts_np).mean()))
        self.action_norm_p95s.append(float(np.percentile(norms_np, 95)))
        self.log_std_means.append(logstd_avg)
        self.saturation_ratios.append(sat_avg)

        self.actor_losses.append(actor_loss_avg)
        self.critic_losses.append(critic_loss_avg)
        self.entropies.append(entropy_avg)
        self.approx_kls.append(kl_avg)
        self.clipfracs.append(clipfrac_avg)

        return actor_loss_avg, critic_loss_avg, entropy_avg, kl_avg, clipfrac_avg

    # ============================================================
    # Train / eval / inference
    # ============================================================
    def train(
        self,
        num_episodes: int = 1000,
        num_timestep: int = 100,
        eval_every: int = 10,
        render_eval: bool = True,
        rollout_len: Optional[int] = None,
    ) -> None:
        episode_horizon = int(num_timestep)
        rollout_steps = int(self.cfg.rollout_len if rollout_len is None else rollout_len)

        for ep in range(int(num_episodes)):
            rollout, ep_ret, ep_buf, n_inner_eps = self._collect_rollout(
                rollout_len=rollout_steps,
                episode_horizon=episode_horizon,
            )
            pi_loss, vf_loss, ent, kl, clipfrac = self.update(rollout)
            self.train_rewards.append(float(ep_ret))
            self.train_buf_metric.append(float(ep_buf))

            if eval_every > 0 and (ep % int(eval_every) == 0):
                eval_ret, eval_buf = self.evaluate(
                    num_timestep=episode_horizon,
                    deterministic=True,
                    render=render_eval,
                )
                self.eval_rewards.append(float(eval_ret))
                self.eval_buf_metric.append(float(eval_buf))

                print(
                    f"[PPO-TANH UPD {ep:04d}] "
                    f"RolloutSteps={rollout_steps}  InnerEp={n_inner_eps}  "
                    f"TrainR={ep_ret:.1f}  EvalR={eval_ret:.1f}  "
                    f"TrainBuf={ep_buf:.2f}  EvalBuf={eval_buf:.2f}  "
                    f"pi_loss={pi_loss:.4f}  vf_loss={vf_loss:.4f}  "
                    f"ent={ent:.3f}  kl={kl:.5f}  clipfrac={clipfrac:.3f}  "
                    f"actAbs={self.action_abs_means[-1]:.2f}  "
                    f"actNormP95={self.action_norm_p95s[-1]:.2f}  "
                    f"logstd={self.log_std_means[-1]:.3f}  "
                    f"sat={self.saturation_ratios[-1]:.3f}"
                )

    @torch.no_grad()
    def evaluate(
        self,
        num_timestep: int = 100,
        deterministic: bool = True,
        render: bool = False,
    ) -> Tuple[float, float]:
        obs = self.env.reset(if_seed=self.if_seed)
        ret = 0.0
        buf_blocks: List[float] = []

        for t in range(int(num_timestep)):
            a = self.select_action(obs, deterministic=deterministic)
            next_obs, r, done, info = self.env.step(self._reshape_action(a))
            ret += float(r)

            if (t + 1) % int(self.cfg.return_every) == 0:
                buf_blocks.append(float(info.get("max_before", 0.0)))
                self._return_to_airship()
                obs = self.env._build_obs()
            else:
                obs = next_obs

        avg_buf = float(np.mean(buf_blocks)) if buf_blocks else 0.0
        if render:
            self.env.render(show=True)
        return float(ret), float(avg_buf)

    @torch.no_grad()
    def inference(self, horizon: int = 100, render: bool = True) -> Tuple[float, float]:
        ret, avg_buf = self.evaluate(num_timestep=horizon, deterministic=True, render=render)
        self.infer_buf_metric.append(avg_buf)
        print(
            f"PPO-TANH Inference Return: {ret:.1f}, "
            f"AvgMaxBufferPer{self.cfg.return_every}Steps={avg_buf:.2f}"
        )
        return ret, avg_buf

    # ============================================================
    # Diagnostics
    # ============================================================
    def debug_one_rollout_actions(self, rollout_len: int = 1000, episode_horizon: int = 100) -> None:
        rollout, ep_ret, ep_buf, n_inner = self._collect_rollout(rollout_len, episode_horizon)
        acts = rollout["act"].reshape(-1, self.n_uavs, 2)
        norms = np.linalg.norm(acts, axis=-1)
        print("rollout raw TrainR:", ep_ret, "TrainBuf:", ep_buf, "InnerEp:", n_inner)
        print("action abs mean:", float(np.abs(acts).mean()))
        print("action abs max:", float(np.abs(acts).max()))
        print("action norm mean:", float(norms.mean()))
        print("action norm p95:", float(np.percentile(norms, 95)))
        print("action norm max:", float(norms.max()))

    # ============================================================
    # Saving / loading
    # ============================================================
    def save_training_logs(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(
            path,
            train_rewards=np.asarray(self.train_rewards, dtype=np.float32),
            train_buf_metric=np.asarray(self.train_buf_metric, dtype=np.float32),
            eval_rewards=np.asarray(self.eval_rewards, dtype=np.float32),
            eval_buf_metric=np.asarray(self.eval_buf_metric, dtype=np.float32),
            actor_losses=np.asarray(self.actor_losses, dtype=np.float32),
            critic_losses=np.asarray(self.critic_losses, dtype=np.float32),
            entropies=np.asarray(self.entropies, dtype=np.float32),
            approx_kls=np.asarray(self.approx_kls, dtype=np.float32),
            clipfracs=np.asarray(self.clipfracs, dtype=np.float32),
            action_abs_means=np.asarray(self.action_abs_means, dtype=np.float32),
            action_norm_p95s=np.asarray(self.action_norm_p95s, dtype=np.float32),
            log_std_means=np.asarray(self.log_std_means, dtype=np.float32),
            saturation_ratios=np.asarray(self.saturation_ratios, dtype=np.float32),
            reward_scale=np.asarray([float(self.cfg.reward_scale)], dtype=np.float32),
        )

    def save_training_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        n = len(self.train_rewards)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode", "train_reward", "train_buf_metric",
                "actor_loss", "critic_loss", "entropy", "approx_kl", "clipfrac",
                "action_abs_mean", "action_norm_p95", "log_std_mean", "saturation_ratio",
            ])
            for i in range(n):
                writer.writerow([
                    i,
                    self.train_rewards[i],
                    self.train_buf_metric[i] if i < len(self.train_buf_metric) else "",
                    self.actor_losses[i] if i < len(self.actor_losses) else "",
                    self.critic_losses[i] if i < len(self.critic_losses) else "",
                    self.entropies[i] if i < len(self.entropies) else "",
                    self.approx_kls[i] if i < len(self.approx_kls) else "",
                    self.clipfracs[i] if i < len(self.clipfracs) else "",
                    self.action_abs_means[i] if i < len(self.action_abs_means) else "",
                    self.action_norm_p95s[i] if i < len(self.action_norm_p95s) else "",
                    self.log_std_means[i] if i < len(self.log_std_means) else "",
                    self.saturation_ratios[i] if i < len(self.saturation_ratios) else "",
                ])

    def save_eval_csv(self, path: str, eval_every: int = 1) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["eval_index", "episode", "eval_reward", "eval_buf_metric"])
            for i, (r, b) in enumerate(zip(self.eval_rewards, self.eval_buf_metric)):
                writer.writerow([i, i * int(eval_every), r, b])

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "cfg_env": self.env_cfg,
            "cfg_ppo": self.cfg,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])

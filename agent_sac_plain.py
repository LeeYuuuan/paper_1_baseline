# agent_sac.py
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import CollectDataEnv
from config import ExpCfg, CFG

from nets import GaussianActor, CriticTwin, ActionSpec
from replay import ReplayBuffer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    # minimal + practical
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 128
    replay_size: int = 100_000

    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4

    auto_alpha: bool = True
    target_entropy: Optional[float] = None  # if None -> -act_dim

    hidden: int = 256
    dropout_p: float = 0.0

    # action range
    act_low: float = -50.0
    act_high: float = 50.0

    # training loop helpers
    warmup_steps: int = 1000
    updates_per_step: int = 1

    # "return-to-airship" hack (keep your original behavior)
    return_every: int = 10


class AgentSAC:
    def __init__(
        self,
        env_cfg: Optional[ExpCfg] = None,
        sac_cfg: Optional[SACConfig] = None,
        device: Optional[str] = None,
        if_seed: bool = False,  # whether to reset env with new seed on each reset()
    ) -> None:
        self.if_seed = if_seed
        self.env_cfg = env_cfg or CFG
        self.env_cfg.validate()

        self.cfg = sac_cfg or SACConfig()

        self.device = torch.device(device) if device is not None else get_device()

        # seed: use exp_seed as "experiment seed"
        seed_everything(int(self.env_cfg.seeds.exp_seed))

        # env
        self.env = CollectDataEnv(self.env_cfg)

        # infer dims
        obs0 = self.env.reset()
        self.obs_dim = int(obs0.shape[0])
        self.n_uavs = int(self.env_cfg.env.n_uavs)
        self.act_dim = 2 * self.n_uavs  # flattened (dx,dy) per uav

        # action spec
        self.action_spec = ActionSpec(low=float(self.cfg.act_low), high=float(self.cfg.act_high))

        # networks
        self.actor = GaussianActor(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden=self.cfg.hidden,
            dropout_p=self.cfg.dropout_p,
            action_spec=self.action_spec,
        ).to(self.device)

        self.critic = CriticTwin(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden=self.cfg.hidden,
            dropout_p=self.cfg.dropout_p,
        ).to(self.device)

        self.critic_target = CriticTwin(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden=self.cfg.hidden,
            dropout_p=self.cfg.dropout_p,
        ).to(self.device)

        self.critic_target.load_state_dict(self.critic.state_dict())

        # optimizers
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr_critic)

        # temperature alpha
        self.log_alpha = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=self.cfg.lr_alpha)

        # entropy target
        if self.cfg.target_entropy is None:
            self.target_entropy = -float(self.act_dim)
        else:
            self.target_entropy = float(self.cfg.target_entropy)

        # replay
        self.replay = ReplayBuffer(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            capacity=self.cfg.replay_size,
            device=str(self.device),
        )

        # logs
        self.train_rewards: List[float] = []
        self.eval_rewards: List[float] = []
        self.train_buf_metric: List[float] = []
        self.eval_buf_metric: List[float] = []
        self.infer_buf_metric: List[float] = []

    # ----------------------
    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def soft_update(self, src: nn.Module, dst: nn.Module, tau: float) -> None:
        for p_t, p in zip(dst.parameters(), src.parameters()):
            p_t.data.mul_(1.0 - tau).add_(tau * p.data)

    # ----------------------
    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Return flat action (act_dim,), already in env range [low, high].
        """
        self.actor.eval()
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1,obs_dim)
        a_env, _, _ = self.actor.sample(s, deterministic=deterministic)
        a = a_env.squeeze(0).cpu().numpy().astype(np.float32)
        return a

    # ----------------------
    def _random_action(self) -> np.ndarray:
        # Uniform in env range
        low, high = float(self.cfg.act_low), float(self.cfg.act_high)
        return np.random.uniform(low, high, size=(self.act_dim,)).astype(np.float32)

    def _reshape_action(self, a_flat: np.ndarray) -> np.ndarray:
        return a_flat.reshape(self.n_uavs, 2)

    # ----------------------
    def update(self) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if len(self.replay) < self.cfg.batch_size:
            return None, None, None

        batch = self.replay.sample(self.cfg.batch_size)
        s, a, r, s2, d = batch.obs, batch.act, batch.rew, batch.next_obs, batch.done

        # ---------- critic update ----------
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(s2, deterministic=False)
            q1_t, q2_t = self.critic_target(s2, a2)
            q_t_min = torch.min(q1_t, q2_t)
            target_q = r + self.cfg.gamma * (1.0 - d) * (q_t_min - self.alpha * logp2)

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_critic.step()

        # ---------- actor update ----------
        a_pi, logp, _ = self.actor.sample(s, deterministic=False)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha * logp - q_pi).mean()

        self.opt_actor.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()

        # ---------- alpha update ----------
        alpha_loss = None
        if self.cfg.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
            self.opt_alpha.zero_grad()
            alpha_loss.backward()
            # torch.nn.utils.clip_grad_norm_(self.log_alpha, 1.0)
            self.opt_alpha.step()

        # ---------- target update ----------
        self.soft_update(self.critic, self.critic_target, self.cfg.tau)

        return (
            float(critic_loss.item()),
            float(actor_loss.item()),
            float(alpha_loss.item()) if alpha_loss is not None else None,
        )

    # ----------------------
    def _return_to_airship(self) -> None:
        """
        Your old logic: every N steps force UAVs back to airship.
        We keep it for compatibility/debug.
        """
        assert self.env.scene is not None
        air = self.env.scene.airship.pos.astype(np.float32)

        for i, uav in enumerate(self.env.scene.uavs):
            uav.pos[...] = air
            uav.prev_pos[...] = air
            # keep traj consistent
            self.env.traj[i].append(uav.pos.copy())

    # ----------------------
    def train(
        self,
        num_episodes: int = 200,
        num_timestep: int = 100,
        eval_every: int = 5,
        render_eval: bool = False,
    ) -> None:
        # -------- warmup --------
        obs = self.env.reset(if_seed=self.if_seed)  # reset with new seed for reproducibility
        for wi in range(int(self.cfg.warmup_steps)):
            a = self._random_action()
            next_obs, r, done, info = self.env.step(self._reshape_action(a))
            self.replay.store(obs, a, r, next_obs, done=False)
            obs = next_obs
            # if (wi + 1) % int(self.cfg.return_every) == 0:
            #     self._return_to_airship()
            #     obs = self.env._build_obs()

        # -------- training episodes --------
        for ep in range(int(num_episodes)):

            obs = self.env.reset(if_seed=self.if_seed)  # reset with new seed for reproducibility
            ep_ret = 0.0
            ep_buf_blocks: List[float] = []

            for t in range(int(num_timestep)):
                a = self.select_action(obs, deterministic=False)
                next_obs, r, done, info = self.env.step(self._reshape_action(a))

                self.replay.store(obs, a, r, next_obs, done=False)

                # buffer metric: use max_before (your old logic)
                ep_buf_blocks.append(float(info.get("max_before", 0.0)))

                # every return_every steps: send uavs back and rebuild obs
                if (t + 1) % int(self.cfg.return_every) == 0:
                    self._return_to_airship()
                    obs = self.env._build_obs()  # rebuild after manual state change
                else:
                    obs = next_obs

                ep_ret += float(r)

                # updates
                for _ in range(int(self.cfg.updates_per_step)):
                    self.update()

            self.train_rewards.append(float(ep_ret))
            self.train_buf_metric.append(float(np.mean(ep_buf_blocks)) if len(ep_buf_blocks) > 0 else 0.0)

            # -------- evaluation --------
            if eval_every > 0 and (ep % int(eval_every) == 0):
                eval_ret, eval_buf = self.evaluate(
                    num_timestep=num_timestep,
                    deterministic=True,
                    render=render_eval,
                )
                self.eval_rewards.append(eval_ret)
                self.eval_buf_metric.append(eval_buf)

                print(
                    f"[EP {ep:04d}] "
                    f"TrainR={ep_ret:.1f}  EvalR={eval_ret:.1f}  "
                    f"TrainBuf={self.train_buf_metric[-1]:.2f}  EvalBuf={eval_buf:.2f}  "
                    f"alpha={self.alpha.item():.3f}"
                )

    # ----------------------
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

        avg_buf = float(np.mean(buf_blocks)) if len(buf_blocks) > 0 else 0.0
        if render:
            self.env.render(show=True)
        return float(ret), float(avg_buf)

    # ----------------------
    @torch.no_grad()
    def inference(self, horizon: int = 100, render: bool = True) -> Tuple[float, float]:
        ret, avg_buf = self.evaluate(num_timestep=horizon, deterministic=True, render=render)
        self.infer_buf_metric.append(avg_buf)
        print(f"Inference Return: {ret:.1f}, AvgMaxBufferPer{self.cfg.return_every}Steps={avg_buf:.2f}")
        return ret, avg_buf

    # ----------------------
    def save_training_logs(self, path: str) -> None:
        np.savez(
            path,
            train_rewards=np.asarray(self.train_rewards, dtype=np.float32),
            train_buf_metric=np.asarray(self.train_buf_metric, dtype=np.float32),
            eval_rewards=np.asarray(self.eval_rewards, dtype=np.float32),
            eval_buf_metric=np.asarray(self.eval_buf_metric, dtype=np.float32),
        )

    def save(self, path: str) -> None:
        payload = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu().numpy(),
            "cfg_env": self.env_cfg,   # keep object for now; later we'll JSON it
            "cfg_sac": self.cfg,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.critic_target.load_state_dict(payload["critic_target"])
        self.log_alpha = torch.tensor(float(payload["log_alpha"]), device=self.device, requires_grad=True)

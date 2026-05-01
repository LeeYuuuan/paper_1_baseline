from __future__ import annotations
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
from agent_sac_plain import SACConfig, get_device, seed_everything


@dataclass
class DDPGConfig(SACConfig):
    # Keep most SAC parameters unchanged.
    # This is a relative noise scale. Actual std = exploration_noise * act_high.
    exploration_noise: float = 0.1


class AgentDDPG:
    def __init__(
        self,
        env_cfg: Optional[ExpCfg] = None,
        ddpg_cfg: Optional[DDPGConfig] = None,
        device: Optional[str] = None,
        if_seed: bool = False,
    ) -> None:
        self.if_seed = if_seed
        self.env_cfg = env_cfg or CFG
        self.env_cfg.validate()

        self.cfg = ddpg_cfg or DDPGConfig()
        self.device = torch.device(device) if device is not None else get_device()

        seed_everything(int(self.env_cfg.seeds.exp_seed))

        self.env = CollectDataEnv(self.env_cfg)

        obs0 = self.env.reset()
        self.obs_dim = int(obs0.shape[0])
        self.n_uavs = int(self.env_cfg.env.n_uavs)
        self.act_dim = 2 * self.n_uavs

        self.action_spec = ActionSpec(
            low=float(self.cfg.act_low),
            high=float(self.cfg.act_high),
        )

        # Reuse GaussianActor as a deterministic actor by always using deterministic=True.
        self.actor = GaussianActor(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden=self.cfg.hidden,
            dropout_p=self.cfg.dropout_p,
            action_spec=self.action_spec,
        ).to(self.device)

        self.actor_target = GaussianActor(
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

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr_critic)

        self.replay = ReplayBuffer(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            capacity=self.cfg.replay_size,
            device=str(self.device),
        )

        self.train_rewards: List[float] = []
        self.eval_rewards: List[float] = []
        self.train_buf_metric: List[float] = []
        self.eval_buf_metric: List[float] = []
        self.infer_buf_metric: List[float] = []

    @torch.no_grad()
    def soft_update(self, src: nn.Module, dst: nn.Module, tau: float) -> None:
        for p_t, p in zip(dst.parameters(), src.parameters()):
            p_t.data.mul_(1.0 - tau).add_(tau * p.data)

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        add_noise: bool = False,
    ) -> np.ndarray:
        """Return flat action in env range [low, high]."""
        self.actor.eval()
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        # DDPG actor is deterministic.
        a_env, _, _ = self.actor.sample(s, deterministic=True)
        a = a_env.squeeze(0).cpu().numpy().astype(np.float32)

        if add_noise and not deterministic:
            noise_std = float(self.cfg.exploration_noise) * float(self.cfg.act_high)
            a = a + np.random.normal(0.0, noise_std, size=a.shape).astype(np.float32)
            a = np.clip(a, float(self.cfg.act_low), float(self.cfg.act_high))

        return a.astype(np.float32)

    def _random_action(self) -> np.ndarray:
        low, high = float(self.cfg.act_low), float(self.cfg.act_high)
        return np.random.uniform(low, high, size=(self.act_dim,)).astype(np.float32)

    def _reshape_action(self, a_flat: np.ndarray) -> np.ndarray:
        return a_flat.reshape(self.n_uavs, 2)

    def update(self) -> Tuple[Optional[float], Optional[float], None]:
        if len(self.replay) < self.cfg.batch_size:
            return None, None, None

        batch = self.replay.sample(self.cfg.batch_size)
        s, a, r, s2, d = batch.obs, batch.act, batch.rew, batch.next_obs, batch.done

        # ---------- critic update ----------
        with torch.no_grad():
            a2, _, _ = self.actor_target.sample(s2, deterministic=True)
            q1_t, _ = self.critic_target(s2, a2)
            target_q = r + self.cfg.gamma * (1.0 - d) * q1_t

        q1, _ = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target_q)

        self.opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_critic.step()

        # ---------- actor update ----------
        a_pi, _, _ = self.actor.sample(s, deterministic=True)
        q1_pi, _ = self.critic(s, a_pi)
        actor_loss = -q1_pi.mean()

        self.opt_actor.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()

        # ---------- target updates ----------
        self.soft_update(self.actor, self.actor_target, self.cfg.tau)
        self.soft_update(self.critic, self.critic_target, self.cfg.tau)

        return float(critic_loss.item()), float(actor_loss.item()), None

    def _return_to_airship(self) -> None:
        assert self.env.scene is not None
        air = self.env.scene.airship.pos.astype(np.float32)

        for i, uav in enumerate(self.env.scene.uavs):
            uav.pos[...] = air
            uav.prev_pos[...] = air
            self.env.traj[i].append(uav.pos.copy())

    def train(
        self,
        num_episodes: int = 200,
        num_timestep: int = 100,
        eval_every: int = 5,
        render_eval: bool = False,
    ) -> None:
        # -------- warmup --------
        obs = self.env.reset(if_seed=self.if_seed)
        for _ in range(int(self.cfg.warmup_steps)):
            a = self._random_action()
            next_obs, r, done, info = self.env.step(self._reshape_action(a))
            self.replay.store(obs, a, r, next_obs, done=False)
            obs = next_obs

        # -------- training episodes --------
        for ep in range(int(num_episodes)):
            obs = self.env.reset(if_seed=self.if_seed)
            ep_ret = 0.0
            ep_buf_blocks: List[float] = []

            for t in range(int(num_timestep)):
                # DDPG needs explicit exploration noise during training.
                a = self.select_action(obs, deterministic=False, add_noise=True)

                next_obs, r, done, info = self.env.step(self._reshape_action(a))
                self.replay.store(obs, a, r, next_obs, done=False)

                ep_buf_blocks.append(float(info.get("max_before", 0.0)))

                if (t + 1) % int(self.cfg.return_every) == 0:
                    self._return_to_airship()
                    obs = self.env._build_obs()
                else:
                    obs = next_obs

                ep_ret += float(r)

                for _ in range(int(self.cfg.updates_per_step)):
                    self.update()

            self.train_rewards.append(float(ep_ret))
            self.train_buf_metric.append(
                float(np.mean(ep_buf_blocks)) if len(ep_buf_blocks) > 0 else 0.0
            )

            if eval_every > 0 and (ep % int(eval_every) == 0):
                eval_ret, eval_buf = self.evaluate(
                    num_timestep=num_timestep,
                    deterministic=True,
                    render=render_eval,
                )
                self.eval_rewards.append(eval_ret)
                self.eval_buf_metric.append(eval_buf)

                print(
                    f"[DDPG EP {ep:04d}] "
                    f"TrainR={ep_ret:.1f}  EvalR={eval_ret:.1f}  "
                    f"TrainBuf={self.train_buf_metric[-1]:.2f}  EvalBuf={eval_buf:.2f}"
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
            a = self.select_action(obs, deterministic=True, add_noise=False)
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

    @torch.no_grad()
    def inference(self, horizon: int = 100, render: bool = True) -> Tuple[float, float]:
        ret, avg_buf = self.evaluate(num_timestep=horizon, deterministic=True, render=render)
        self.infer_buf_metric.append(avg_buf)
        print(
            f"DDPG Inference Return: {ret:.1f}, "
            f"AvgMaxBufferPer{self.cfg.return_every}Steps={avg_buf:.2f}"
        )
        return ret, avg_buf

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
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "cfg_env": self.env_cfg,
            "cfg_ddpg": self.cfg,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        if "actor_target" in payload:
            self.actor_target.load_state_dict(payload["actor_target"])
        else:
            self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic.load_state_dict(payload["critic"])
        self.critic_target.load_state_dict(payload["critic_target"])
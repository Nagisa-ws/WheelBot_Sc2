"""Training PPO MURNI (Stable-Baselines3) + kurikulum per jalur + pencatatan. Dipakai oleh Mission1/train_mission1.py dan Mission2/train_mission2.py (bagian PPO)."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from .config import load_env_config, load_yaml
from .obs import CMD_SLICE, MODE_IDX
from .robot_spec import ROOT


def make_env(EnvCls, cfg, seed, level=None, eval_mode=False):
    def _f():
        torch.set_num_threads(1)
        return EnvCls(cfg, level=level, eval_mode=eval_mode, seed=seed)
    return _f


class CurriculumCallback(BaseCallback):
    """Mencatat tiap episode, menaikkan level kurikulum PER JALUR, menyimpan model terbaik / per level / berkala.

    Jalur (curriculum.tracks di env_config.yaml), mis. `tangga`, `tanjakan`, `datar`, masing-masing punya daftar level
    dan jendela success rate sendiri. Satu jalur naik level bila success rate-nya >= advance_success_rate, tanpa
    menunggu jalur lain -- tanjakan yang sulit tidak menahan kenaikan tinggi anak tangga, dan sebaliknya."""

    def __init__(self, env_cfg: dict, ppo_cfg: dict, out_dir: Path, start_levels: dict | None = None,
                 max_minutes: float | None = None, prev_state: dict | None = None):
        super().__init__()
        self.max_minutes = max_minutes
        cur, cc = env_cfg.get("curriculum", {}), ppo_cfg.get("curriculum", {})
        self.tracks = cur.get("tracks", {"utama": {"levels": [{}]}})
        self.names = list(self.tracks)
        self.advance = float(cur.get("advance_success_rate", 0.8))
        self.window_n = int(cc.get("window_episodes", 100))
        self.min_n = {k: int(self.tracks[k].get("min_episodes", cc.get("min_episodes", 60))) for k in self.names}
        self.enabled = bool(cc.get("enabled", True))
        self.level = {k: int(self.tracks[k].get("start_level", 0)) for k in self.names}
        self.level.update({k: int(v) for k, v in (start_levels or {}).items() if k in self.level})
        self.window = {k: deque(maxlen=self.window_n) for k in self.names}
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "checkpoints").mkdir(exist_ok=True)
        # melanjutkan run yang sama: catatan disambung (bukan ditimpa)
        prev = prev_state or {}
        self.step0 = int(prev.get("timesteps", 0))
        self.wall0 = 60.0 * float(prev.get("wall_minutes", 0.0))
        self.n_episodes = int(prev.get("episodes", 0))
        self.passed = {k: list(prev.get("tracks", {}).get(k, {}).get("passed_levels", [])) for k in self.names}
        self.level_log = list(prev.get("level_log", [])) or [
            dict(timesteps=0, track=k, level=self.level[k], name=self._name(k)) for k in self.names]
        mode = "a" if prev else "w"
        self.ep_file = open(self.out / "episodes.csv", mode, newline="")
        self.ep_writer = None
        self._ep_header = mode == "w" or (self.out / "episodes.csv").stat().st_size == 0
        self.pg_file = open(self.out / "progress.csv", mode, newline="")
        self.pg_writer = csv.writer(self.pg_file)
        if mode == "w" or (self.out / "progress.csv").stat().st_size == 0:
            head = ["timesteps", "wall_s"]
            for k in self.names:
                head += [f"{k}_level", f"{k}_name", f"{k}_success", f"{k}_n"]
            self.pg_writer.writerow(head + ["ep_return_mean", "ep_len_s", "fps"])
        b = prev.get("best") or {}
        self.best = tuple(b.get("key", [-1])) if prev else (-1,)
        self.ckpt_freq = int(ppo_cfg["run"].get("ckpt_freq", 500_000))
        self.print_every = float(ppo_cfg.get("runtime", {}).get("progress_print_interval_sec", 30))
        self._last_print = 0.0
        self._last_ckpt = 0
        self._last_save = 0
        self.ret = None
        self.ep_returns = deque(maxlen=200)
        self.ep_lens = deque(maxlen=200)

    def _name(self, k: str, lvl: int | None = None) -> str:
        lv = self.tracks[k]["levels"]
        return lv[min(self.level[k] if lvl is None else lvl, len(lv) - 1)].get("name", "")

    @property
    def steps(self) -> int:
        return self.step0 + self.num_timesteps

    def _on_training_start(self):
        self.t0 = time.time()
        self.ret = np.zeros(self.training_env.num_envs)
        for k in self.names:
            self.training_env.env_method("set_track_level", k, self.level[k])

    def _on_step(self) -> bool:
        raw = self.training_env.get_original_reward() if hasattr(self.training_env, "get_original_reward") \
            else self.locals["rewards"]
        self.ret += raw
        for i, info in enumerate(self.locals["infos"]):
            ep = info.get("ep")
            if ep is None:
                continue
            self.n_episodes += 1
            ep = dict(ep, timesteps=self.steps, ep_return=float(self.ret[i]))
            self.ep_returns.append(self.ret[i]); self.ep_lens.append(ep["length_s"]); self.ret[i] = 0.0
            if self.ep_writer is None:
                fields = list(ep.keys())
                if not self._ep_header:                          # melanjutkan: pakai kolom file yang sudah ada
                    with open(self.out / "episodes.csv", newline="") as f:
                        fields = next(csv.reader(f))
                self.ep_writer = csv.DictWriter(self.ep_file, fieldnames=fields, extrasaction="ignore", restval="")
                if self._ep_header:
                    self.ep_writer.writeheader()
            self.ep_writer.writerow(ep)
            k = ep.get("track", self.names[0])
            if k in self.window and ep["level"] == self.level[k] and ep.get("counts", True):
                self.window[k].append(float(ep["success"]))
        if (self.out / "STOP").exists():                     # berhenti rapi: buat file kosong bernama STOP di folder keluaran
            (self.out / "STOP").unlink()
            print("  file STOP ditemukan -> training dihentikan", flush=True)
            return False
        if self.max_minutes is not None and (time.time() - self.t0) > 60.0 * self.max_minutes:
            print(f"  batas waktu {self.max_minutes:.0f} menit tercapai -> training dihentikan", flush=True)
            return False
        return True

    def success_rate(self, k: str | None = None) -> float:
        w = self.window[k or self.names[0]]
        return float(np.mean(w)) if w else 0.0

    def _key(self) -> tuple:
        """Urutan 'lebih baik': level tiap jalur menurut urutan di config (jalur pertama = fokus), lalu success rate."""
        return tuple(self.level[k] for k in self.names) + (round(self.success_rate(), 4),)

    def _on_rollout_end(self):
        if getattr(self, "warmup_steps", 0) and self.num_timesteps >= self.warmup_steps:
            set_actor_trainable(self.model, True)
            self.warmup_steps = 0
            print(f"  pemanasan critic selesai pada {self.steps:,} langkah -> policy mulai dilatih", flush=True)
        wall = self.wall0 + time.time() - self.t0
        fps = self.num_timesteps / max(time.time() - self.t0, 1e-6)
        row = [self.steps, round(wall, 1)]
        for k in self.names:
            row += [self.level[k], self._name(k), round(self.success_rate(k), 4), len(self.window[k])]
            self.logger.record(f"curriculum/{k}_level", self.level[k])
            self.logger.record(f"curriculum/{k}_success", self.success_rate(k))
        self.pg_writer.writerow(row + [round(float(np.mean(self.ep_returns)) if self.ep_returns else 0.0, 2),
                                       round(float(np.mean(self.ep_lens)) if self.ep_lens else 0.0, 2), round(fps, 1)])
        self.pg_file.flush(); self.ep_file.flush()
        k0 = self.names[0]
        if len(self.window[k0]) >= self.min_n[k0] and self._key() > self.best:
            self.best = self._key()
            self.model.save(self.out / "best_model")
            json.dump(dict(levels={k: dict(level=self.level[k], name=self._name(k),
                                           success_rate=self.success_rate(k)) for k in self.names},
                           timesteps=self.steps), open(self.out / "best_model_info.json", "w"), indent=1)
        if self.num_timesteps - self._last_save >= 40_000:       # bobot terakhir + keadaan kurikulum selalu tersimpan,
            self._last_save = self.num_timesteps                 # jadi run yang terputus bisa dilanjutkan (--resume)
            self.model.save(self.out / "final_model")
            self._write_state()
        if self.num_timesteps - self._last_ckpt >= self.ckpt_freq:
            self._last_ckpt = self.num_timesteps
            self.model.save(self.out / "checkpoints" / f"step_{self.steps}")
        if time.time() - self._last_print > self.print_every:
            self._last_print = time.time()
            print(f"[{self.steps:>9,d} langkah | {wall / 60:5.1f} mnt | {fps:5.0f} fps] "
                  + " | ".join(f"{k} L{self.level[k]} ({self._name(k)}) {self.success_rate(k) * 100:3.0f}% "
                               f"({len(self.window[k])} ep)" for k in self.names)
                  + f" | return {np.mean(self.ep_returns) if self.ep_returns else 0:7.1f}", flush=True)
        if not self.enabled:
            return
        changed = False
        for k in self.names:
            n, sr, lv = len(self.window[k]), self.success_rate(k), self.tracks[k]["levels"]
            if self.level[k] >= len(lv) - 1 or n < self.min_n[k] or sr < self.advance:
                continue
            self.passed[k].append(dict(level=self.level[k], name=self._name(k), success_rate=sr,
                                       timesteps=self.steps, cfg=lv[self.level[k]]))
            self.model.save(self.out / "checkpoints" / f"{k}_level{self.level[k]}_lulus")
            self.level[k] += 1
            self.window[k].clear()
            self.training_env.env_method("set_track_level", k, self.level[k])
            self.level_log.append(dict(timesteps=self.steps, track=k, level=self.level[k], name=self._name(k),
                                       prev_success=sr))
            changed = True
            print(f"  >>> jalur {k}: NAIK ke level {self.level[k]} ({self._name(k)}) pada {self.steps:,} langkah "
                  f"(sukses level sebelumnya {sr * 100:.0f}%)", flush=True)
        if changed:
            self._write_state()

    def _write_state(self, final: bool = False):
        tr = {}
        for k in self.names:
            n, sr, lv = len(self.window[k]), self.success_rate(k), self.tracks[k]["levels"]
            passed = list(self.passed[k])
            if final and self.level[k] == len(lv) - 1 and n >= self.min_n[k] and sr >= self.advance \
                    and not any(p["level"] == self.level[k] for p in passed):       # level terakhir juga dicatat
                passed.append(dict(level=self.level[k], name=self._name(k), success_rate=sr, timesteps=self.steps,
                                   cfg=lv[self.level[k]]))
                self.passed[k] = passed
            tr[k] = dict(level=self.level[k], level_name=self._name(k), success_rate=sr, n_window=n,
                         n_levels=len(lv), passed_levels=passed)
        json.dump(dict(tracks=tr, best=dict(key=list(self.best)), level_log=self.level_log,
                       episodes=self.n_episodes, timesteps=self.steps,
                       wall_minutes=(self.wall0 + time.time() - self.t0) / 60),
                  open(self.out / "curriculum_state.json", "w"), indent=1)

    def _on_training_end(self):
        self._write_state(final=True)
        self.ep_file.close(); self.pg_file.close()


def _activation(name: str):
    return {"tanh": torch.nn.Tanh, "elu": torch.nn.ELU, "relu": torch.nn.ReLU}[name.lower()]


def build_model(venv, ppo_cfg: dict, seed: int, tb_dir: Path | None, device: str) -> PPO:
    p = ppo_cfg["ppo"]
    lr = p["learning_rate"]
    if p.get("lr_schedule", "constant") == "linear":
        lr0 = float(lr); lr = lambda frac: lr0 * max(frac, 0.1)
    return PPO("MlpPolicy", venv, n_steps=p["n_steps"], batch_size=p["batch_size"], n_epochs=p["n_epochs"],
               learning_rate=lr, gamma=p["gamma"], gae_lambda=p["gae_lambda"], clip_range=p["clip_range"],
               ent_coef=p["ent_coef"], vf_coef=p["vf_coef"], max_grad_norm=p["max_grad_norm"],
               target_kl=p.get("target_kl"), seed=seed, device=device, verbose=0,
               # eksplorasi yang DITAHAN beberapa langkah (gSDE): derau aksi tidak diganti tiap 0,02 s, melainkan tiap
               # sde_sample_freq langkah, sehingga robot sempat merasakan akibat "dorong lebih lemah selama 0,3 s"
               use_sde=bool(p.get("use_sde", False)), sde_sample_freq=int(p.get("sde_sample_freq", -1)),
               tensorboard_log=str(tb_dir) if tb_dir else None,
               policy_kwargs=dict(net_arch=dict(pi=list(p["net_arch"]), vf=list(p["net_arch"])),
                                  activation_fn=_activation(p["activation_fn"]), log_std_init=p["log_std_init"]))


def transfer_weights(model: PPO, src_zip: Path, tcfg: dict):
    """Memuat bobot tahap sebelumnya (jaringan sama di kedua tahap)."""
    src = PPO.load(src_zip, device=model.device)
    sd, own = src.policy.state_dict(), model.policy.state_dict()
    for k, v in sd.items():
        if v.shape != own[k].shape and (v.dim() != 2 or own[k].dim() != 2 or v.shape[0] != own[k].shape[0]):
            sd[k] = own[k]                           # bentuk derau eksplorasi berbeda (gSDE): pakai nilai awal yang baru
            continue
        if v.shape != own[k].shape:                  # model lama dengan masukan lebih sedikit (mis. tanpa saklar mode):
            w = torch.zeros_like(own[k])             # kolom masukan baru diisi nol -> perilaku awal = model lama
            w[:, :v.shape[1]] = v
            sd[k] = w
            print(f"  {k}: masukan {v.shape[1]} -> {w.shape[1]} (kolom baru bernilai nol)")
    model.policy.load_state_dict(sd)
    if tcfg.get("zero_mode_input", True):            # tahap sebelumnya tidak pernah melihat saklar mode = 1
        with torch.no_grad():
            for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
                net[0].weight[:, MODE_IDX] = 0.0
    if tcfg.get("zero_cmd_inputs", False):
        with torch.no_grad():
            for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
                net[0].weight[:, CMD_SLICE] = 0.0
    if tcfg.get("log_std") is not None:
        with torch.no_grad():
            model.policy.log_std.fill_(float(tcfg["log_std"]))
    print(f"Bobot ditransfer dari {src_zip}")


def set_actor_trainable(model, on: bool):
    """Membekukan / melepas bagian policy (aktor). Saat pindah tahap, fungsi nilai (critic) belum mengenal hadiah yang
    baru; kalau policy langsung ikut diperbarui, pembaruan awalnya didasarkan pada penilaian yang salah dan merusak
    kemampuan yang sudah ada. Jadi critic dilatih sendiri dulu beberapa ratus ribu langkah."""
    pol = model.policy
    for p in list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters()) + [pol.log_std]:
        p.requires_grad_(on)


def _parse_levels(items) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k] = int(v)
    return out


def run_training(stage: str, EnvCls, stage_dir: Path, argv=None):
    ap = argparse.ArgumentParser(description=f"Training PPO murni - {stage}")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder keluaran (bawaan: output_training/<tahap>)")
    ap.add_argument("--init-from", default=None, help="model .zip untuk transfer bobot (menimpa ppo_config)")
    ap.add_argument("--resume", action="store_true",
                    help="lanjutkan run di folder keluaran yang sama (bobot final_model + level kurikulum terakhir)")
    ap.add_argument("--start-levels", nargs="*", default=None, metavar="JALUR=LEVEL",
                    help="level awal per jalur, mis. tangga=2 tanjakan=1")
    ap.add_argument("--vec-env", default=None, choices=["dummy", "subproc"])
    ap.add_argument("--log-std", type=float, default=None, help="log simpangan baku aksi saat transfer bobot")
    ap.add_argument("--max-minutes", type=float, default=None, help="hentikan training (dengan rapi) setelah sekian menit")
    ap.add_argument("--payload-height", type=float, default=None,
                    help="tinggi massa tambahan di atas pivot arm (m); menimpa env_defaults.yaml")
    ap.add_argument("--mu", type=float, default=None, help="koefisien gesek ban (menimpa env_defaults.yaml)")
    args = ap.parse_args(argv)

    over = {}
    if args.payload_height is not None:
        over.setdefault("model", {})["payload"] = {"height": args.payload_height}
    if args.mu is not None:
        over.setdefault("domain_randomization", {})["tyre_friction"] = [args.mu, args.mu]
    env_cfg = load_env_config(stage_dir / "configs" / "env_config.yaml", over)
    ppo_cfg = load_yaml(stage_dir / "configs" / "ppo_config.yaml")
    run = ppo_cfg["run"]
    total = int(args.timesteps or run["timesteps"])
    n_envs = int(args.n_envs or run["n_envs"])
    seed = int(args.seed if args.seed is not None else run["seed"])
    device = args.device or ppo_cfg.get("runtime", {}).get("device", "cpu")
    out = Path(args.out) if args.out else ROOT / "output_training" / stage
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(ppo_cfg.get("runtime", {}).get("torch_num_threads", 1)))

    prev = None
    if args.resume and (out / "curriculum_state.json").exists():
        prev = json.load(open(out / "curriculum_state.json"))
    start = {k: v["level"] for k, v in (prev or {}).get("tracks", {}).items()}
    start.update(_parse_levels(args.start_levels))

    fns = [make_env(EnvCls, env_cfg, seed * 1000 + i + (prev or {}).get("timesteps", 0) % 997, level=start)
           for i in range(n_envs)]
    kind = args.vec_env or run.get("vec_env", "subproc")
    venv = SubprocVecEnv(fns, start_method="fork") if kind == "subproc" else DummyVecEnv(fns)
    nz = ppo_cfg.get("normalization", {})
    venv = VecNormalize(venv, norm_obs=False, norm_reward=bool(nz.get("norm_reward", True)),
                        clip_reward=float(nz.get("clip_reward", 10.0)), gamma=ppo_cfg["ppo"]["gamma"])
    model = build_model(venv, ppo_cfg, seed, out / "tb_logs", device)

    tcfg = dict(ppo_cfg.get("transfer", {}))
    if args.log_std is not None:
        tcfg["log_std"] = args.log_std
    src = args.init_from or (tcfg.get("from") if tcfg.get("enabled") else None)
    if args.resume and (out / "final_model.zip").exists():          # melanjutkan: bobot dan log_std apa adanya
        src, tcfg = out / "final_model.zip", ({"log_std": args.log_std} if args.log_std is not None else {})
    if src:
        src = Path(src)
        if not src.is_absolute() and not src.exists():
            src = ROOT / src
        if src.exists():
            transfer_weights(model, src, tcfg)
            if not args.resume and tcfg.get("critic_warmup_steps"):
                set_actor_trainable(model, False)
                warm = int(tcfg["critic_warmup_steps"])
                print(f"  pemanasan critic: {warm:,} langkah pertama hanya fungsi nilai yang dilatih (policy dibekukan)")
        else:
            print(f"PERINGATAN: model transfer {src} tidak ada -> training dari nol")

    cb = CurriculumCallback(env_cfg, ppo_cfg, out, start, args.max_minutes, prev)
    cb.warmup_steps = locals().get("warm", 0)
    json.dump(dict(env=env_cfg, ppo=ppo_cfg, args=vars(args), n_envs=n_envs, total_timesteps=total),
              open(out / "config_used.json", "w"), indent=1, default=str)
    print(f"== {stage}: PPO | {total:,} langkah | {n_envs} env ({kind}) | keluaran: {out}", flush=True)
    t0 = time.time()
    model.learn(total_timesteps=total, callback=cb, progress_bar=False)
    model.save(out / "final_model")
    if not (out / "best_model.zip").exists():
        model.save(out / "best_model")
    venv.close()
    print(f"== selesai {stage}: {(time.time() - t0) / 60:.1f} menit | "
          + " | ".join(f"{k} L{cb.level[k]} ({cb._name(k)}) {cb.success_rate(k) * 100:.0f}%" for k in cb.names),
          flush=True)
    return out

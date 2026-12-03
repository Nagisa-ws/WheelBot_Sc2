"""Mission 2: belajar NAIK TANJAKAN dan NAIK TANGGA. Dua bagian, dijalankan berurutan:

  ppo      PPO tanjakan + jalan/seimbang (bobot awal = Mission 1). Model ini dipakai untuk tanjakan dan untuk
           menyeimbangkan robot SETELAH naik anak tangga. (Konfigurasinya juga melatih tangga dengan PPO murni,
           seperti saat model yang dipakai dilatih; di tugas akhir tangga dinaiki oleh aturan.)
           -> output_training/mission2/ppo/
  koreksi  koreksi PPO kecil (+-2 N m) di atas torsi aturan memanjat dari persamaan tau_tahan, dengan kurikulum
           gesekan 2,4 -> 2,2 -> 2,1 -> 2,0. Memakai model jalan Mission 1 dan model seimbang bagian `ppo`.
           -> output_training/mission2/koreksi/ (koreksi_gesek<mu>.zip tiap gesekan yang lulus, uji.csv, episode.csv)

    python Mission2/train_mission2.py                          # kedua bagian (anggaran penuh)
    python Mission2/train_mission2.py --bagian ppo --timesteps 6000000 --max-minutes 90
    python Mission2/train_mission2.py --bagian koreksi --timesteps 1000000
    python Mission2/train_mission2.py --bagian koreksi --lanjut output_training/mission2/koreksi/terakhir.zip --mulai-mu 2.0

Tangga dari aturan saja (tanpa training) sudah naik; lihat Mission2/uji_tangga.py dan README."""
import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from shared.robot_spec import ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "output_training" / "mission2"


# ---------------------------------------------------------------------- bagian ppo
def latih_ppo(argv):
    from Mission2.envs.medan_env import Mission2Env
    from shared.trainer import run_training
    run_training("mission2/ppo", Mission2Env, HERE, argv)


# ---------------------------------------------------------------------- bagian koreksi
def _buat_env(cfg, seed):
    def f():
        torch.set_num_threads(1)
        from Mission2.memanjat.gym_koreksi import KoreksiGym
        return KoreksiGym(cfg, seed)
    return f


def latih_koreksi(a, cfg, out: Path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    from Mission2.uji_tangga import jalankan
    kk = cfg["koreksi"]
    mus = [float(m) for m in kk["gesekan_kurikulum"]]
    out.mkdir(parents=True, exist_ok=True)

    class Kurikulum(BaseCallback):
        def __init__(self, i_mu):
            super().__init__()
            self.i, self.win = i_mu, deque(maxlen=int(kk["jendela"]))
            self.last_uji, self.t0 = -10 ** 9, time.time()
            self.f_ep = open(out / "episode.csv", "a", newline=""); self.w_ep = csv.writer(self.f_ep)
            self.f_uji = open(out / "uji.csv", "a", newline=""); self.w_uji = csv.writer(self.f_uji)

        def _on_training_start(self):
            self.training_env.env_method("set_mu", mus[self.i])

        def _on_step(self):
            for info in self.locals["infos"]:
                ep = info.get("ep")
                if ep:
                    self.win.append(float(ep["berhasil"]))
                    self.w_ep.writerow([self.num_timesteps, ep["mu"], int(ep["berhasil"]), ep["naik"], int(ep["jatuh"])])
            if a.max_minutes and time.time() - self.t0 > 60 * a.max_minutes:
                print("  batas waktu tercapai -> training dihentikan", flush=True)
                return False
            return True

        def _on_rollout_end(self):
            mu, sr = mus[self.i], (float(np.mean(self.win)) if self.win else 0.0)
            if self.num_timesteps - self.last_uji >= int(kk["uji_tiap"]):        # uji deterministik, seed tetap
                self.last_uji = self.num_timesteps
                self.model.save(out / "terakhir")
                df = jalankan(cfg, mu, int(kk["uji_n"]), 50_000, 2, str(out / "terakhir.zip"))
                self.w_uji.writerow([self.num_timesteps, mu, df.berhasil.mean(), (df.naik >= df.n).mean(),
                                     df.jatuh.mean()])
                self.f_uji.flush(); self.f_ep.flush()
                print(f"[{self.num_timesteps:>9,d} langkah | {(time.time() - self.t0) / 60:5.1f} mnt] gesekan {mu}: "
                      f"training {sr * 100:3.0f}% ({len(self.win)} ep) | uji deterministik "
                      f"{df.berhasil.mean() * 100:3.0f}%", flush=True)
            if len(self.win) == self.win.maxlen and sr >= float(kk["naik_bila"]) and self.i < len(mus) - 1:
                self.model.save(out / f"koreksi_gesek{mu}")
                self.i += 1
                self.win.clear()
                self.training_env.env_method("set_mu", mus[self.i])
                print(f"  >>> gesekan {mu} LULUS ({sr * 100:.0f}%) -> turun ke {mus[self.i]}", flush=True)

    venv = VecNormalize(SubprocVecEnv([_buat_env(cfg, 1000 + i) for i in range(a.n_envs)], start_method="fork"),
                        norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    if a.lanjut:
        model = PPO.load(a.lanjut, env=venv, device="cpu")
    else:
        model = PPO("MlpPolicy", venv, n_steps=256, batch_size=256, n_epochs=8, learning_rate=3e-4, gamma=0.99,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.03,
                    device="cpu", seed=1, policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]),
                                                             activation_fn=torch.nn.Tanh, log_std_init=-2.0))
        with torch.no_grad():                    # koreksi awal = 0 -> mulai tepat dari perilaku aturan saja
            model.policy.action_net.weight.zero_(); model.policy.action_net.bias.zero_()
    i_mu = mus.index(a.mulai_mu) if a.mulai_mu is not None else 0
    print(f"== mission2/koreksi | {a.timesteps:,} langkah | {a.n_envs} env | gesekan mulai {mus[i_mu]} | "
          f"jalan: {cfg['model']['jalan']} | seimbang: {cfg['model']['seimbang']} | keluaran: {out}", flush=True)
    model.learn(a.timesteps, callback=Kurikulum(i_mu), progress_bar=False)
    model.save(out / "terakhir")
    venv.close()
    print(f"== selesai mission2/koreksi: model per gesekan yang lulus di {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bagian", choices=["ppo", "koreksi", "semua"], default="semua")
    ap.add_argument("--out", default=None, help="folder keluaran Mission 2 (bawaan output_training/mission2)")
    ap.add_argument("--timesteps", type=int, default=None,
                    help="anggaran langkah (ppo: bawaan ppo_config.yaml; koreksi: bawaan 1 000 000)")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--init-from", default=None, help="[ppo] model Mission 1 untuk bobot awal")
    ap.add_argument("--jalan", default=None, help="[koreksi] model PPO jalan (bawaan dari tangga.yaml)")
    ap.add_argument("--n-envs", type=int, default=None, help="jumlah simulasi paralel (koreksi: bawaan 4)")
    ap.add_argument("--lanjut", default=None, help="[koreksi] lanjutkan dari model koreksi .zip")
    ap.add_argument("--mulai-mu", type=float, default=None, help="[koreksi] gesekan awal kurikulum")
    a, rest = ap.parse_known_args()
    out = Path(a.out) if a.out else OUT
    if a.bagian in ("ppo", "semua"):
        argv = ["--out", str(out / "ppo")] + rest
        if a.timesteps:
            argv += ["--timesteps", str(a.timesteps)]
        if a.max_minutes:
            argv += ["--max-minutes", str(a.max_minutes)]
        if a.init_from:
            argv += ["--init-from", a.init_from]
        if a.n_envs:
            argv += ["--n-envs", str(a.n_envs)]
        latih_ppo(argv)
    if a.bagian in ("koreksi", "semua"):
        from Mission2.uji_tangga import muat_konfigurasi
        cfg = muat_konfigurasi()
        if (out / "ppo" / "best_model.zip").exists():           # model seimbang = hasil bagian ppo di folder ini
            cfg["model"]["seimbang"] = str(out / "ppo" / "best_model.zip")
        if a.jalan:
            cfg["model"]["jalan"] = a.jalan
        a.timesteps = a.timesteps or 1_000_000
        a.n_envs = a.n_envs or 4
        latih_koreksi(a, cfg, out / "koreksi")


if __name__ == "__main__":
    main()

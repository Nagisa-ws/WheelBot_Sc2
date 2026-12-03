"""Uji TANGGA tanpa browser (MuJoCo, banyak episode): mulai berdiri, jalan, naik semua anak tangga, berhenti, diam.

    python Mission2/uji_tangga.py --mu 2.2 --n 200                        # 1 anak tangga 15 cm, aturan saja
    python Mission2/uji_tangga.py --mu 2.1 --n 200 --koreksi              # + koreksi PPO (model menurut gesekan)
    python Mission2/uji_tangga.py --mu 2.2 --tinggi 9 12 13 15 --jumlah 1 2 3 --n 100   # tabel tinggi x jumlah

Tiap episode diacak seperti training: massa badan +-5 %, gain motor +-8 %, jeda motor 0-8 ms, redaman sendi x0,5-2,
derau sensor, jarak awal 0,3-0,9 m, perintah 0,3-0,5 m/s, lebar injakan 0,5-0,6 m (atau --injakan)."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared.config import load_env_config  # noqa: E402
from shared.robot_spec import ROOT  # noqa: E402

KONFIG = ROOT / "Mission2" / "configs" / "tangga.yaml"


def muat_konfigurasi():
    return load_env_config(KONFIG)


def _kerja(job):
    from Mission2.memanjat.kendali import KendaliHibrida
    from Mission2.memanjat.lingkungan import RobotTangga
    cfg, seeds, mu, koreksi, acak, n, tinggi, injakan = job
    r = RobotTangga(cfg, acak=acak, seed=int(seeds[0]))
    k = KendaliHibrida(cfg, r.com_model, r.arm_stop, tinggi, koreksi=koreksi, dt=r.dt)
    rows = []
    for s in seeds:
        r.reset(mu, int(s), n=n, tinggi=tinggi, injakan=injakan)
        k.reset(r.rise)
        done = False
        while not done:
            done, fell = r.step(k(r.observasi()))
        rows.append(dict(seed=int(s), berhasil=r.berhasil, naik=r.steps_done, n=r.n, jatuh=r.fell, fase=k.fase))
    return rows


def jalankan(cfg, mu, n_ep, seed0=30_000, procs=2, koreksi=None, acak=True, jumlah=1, tinggi=0.15, injakan=None):
    seeds = np.arange(seed0, seed0 + n_ep)
    jobs = [(cfg, seeds[i::procs], mu, koreksi, acak, jumlah, tinggi, injakan) for i in range(procs)]
    with Pool(procs) as p:
        rows = [r for part in p.map(_kerja, jobs) for r in part]
    return pd.DataFrame(rows).sort_values("seed")


def ringkas(df) -> dict:
    semua = df.naik >= df.n
    return dict(berhasil=df.berhasil.mean(), semua_naik=semua.mean(), jatuh=df.jatuh.mean(),
                tidak_naik=((df.naik == 0) & ~df.jatuh).mean(), naik_rata=df.naik.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mu", type=float, default=2.2, help="gesekan ban")
    ap.add_argument("--n", type=int, default=100, help="episode per sel")
    ap.add_argument("--tinggi", type=float, nargs="+", default=[15.0], help="tinggi anak tangga (cm)")
    ap.add_argument("--jumlah", type=int, nargs="+", default=[1], help="jumlah anak tangga")
    ap.add_argument("--injakan", type=float, default=None, help="lebar injakan tetap (cm); bawaan acak 50-60 cm")
    ap.add_argument("--koreksi", nargs="?", const="auto", default=None,
                    help="pakai koreksi PPO (tanpa nilai: model dari tangga.yaml menurut gesekan)")
    ap.add_argument("--seed", type=int, default=30_000)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--tanpa-acak", action="store_true")
    ap.add_argument("--csv", default=None, help="simpan tabel hasil")
    a = ap.parse_args()
    from Mission2.memanjat.kendali import model_koreksi
    cfg = muat_konfigurasi()
    kor = model_koreksi(cfg, a.mu) if a.koreksi == "auto" else a.koreksi
    inj = None if a.injakan is None else a.injakan / 100.0
    print(f"gesekan {a.mu} | koreksi: {kor or 'tidak'} | {a.n} episode per sel | injakan "
          f"{'acak 50-60' if inj is None else a.injakan} cm")
    print(f"{'tinggi':>7s} {'jumlah':>6s} | {'BERHASIL':>8s} {'semua naik':>10s} {'jatuh':>6s} {'tdk naik':>8s} {'naik rata':>9s}")
    out = []
    for h in a.tinggi:
        for n in a.jumlah:
            s = ringkas(jalankan(cfg, a.mu, a.n, a.seed, a.procs, kor, not a.tanpa_acak, n, h / 100.0, inj))
            out.append(dict(tinggi_cm=h, jumlah=n, mu=a.mu, koreksi=bool(kor), **s))
            print(f"{h:5.1f}cm {n:6d} | {s['berhasil'] * 100:7.1f}% {s['semua_naik'] * 100:9.1f}% {s['jatuh'] * 100:5.1f}% "
                  f"{s['tidak_naik'] * 100:7.1f}% {s['naik_rata']:9.2f}", flush=True)
    if a.csv:
        pd.DataFrame(out).to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()

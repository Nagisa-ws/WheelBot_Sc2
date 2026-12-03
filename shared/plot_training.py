"""Grafik proses training dari output_training/<misi>/{progress.csv, episodes.csv, curriculum_state.json}.

    python shared/plot_training.py mission1 mission2/ppo
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared import evaluate as E  # noqa: E402


COLORS = [E.C_SIM, E.C_AUX, E.C_GREY, E.C_EQ]


def plot(stage: str, out_root=None):
    d = (out_root or E.OUT_ROOT) / stage
    pg, ep = pd.read_csv(d / "progress.csv"), pd.read_csv(d / "episodes.csv")
    st = json.load(open(d / "curriculum_state.json")) if (d / "curriculum_state.json").exists() else {}
    tracks = [c[:-6] for c in pg.columns if c.endswith("_level")]
    E.style()
    fig, ax = plt.subplots(4, 1, figsize=(9.5, 11.0), sharex=True)
    x = pg.timesteps / 1e6
    for i, k in enumerate(tracks):
        c = COLORS[i % len(COLORS)]
        ax[0].plot(x, 100 * pg[f"{k}_success"], color=c, label=k)
        ax[1].step(x, pg[f"{k}_level"], where="post", color=c, label=k)
        last = pg.iloc[-1]
        ax[1].annotate(str(last[f"{k}_name"]), (x.iloc[-1], last[f"{k}_level"]), fontsize=8, color=c,
                       xytext=(4, 0), textcoords="offset points", va="center")
    ax[0].axhline(80, color="k", ls="--", lw=1, alpha=0.6, label="ambang naik level (80 %)")
    ax[0].set_ylabel("success rate level aktif (%)"); ax[0].set_ylim(-3, 103); ax[0].legend(fontsize=8, ncol=4)
    ax[0].set_title(f"{stage}: proses training PPO murni")
    ax[1].set_ylabel("level kurikulum per jalur"); ax[1].yaxis.get_major_locator().set_params(integer=True)
    ax[1].legend(fontsize=8, ncol=4, loc="upper left")
    ax[2].plot(x, pg.ep_return_mean, color=E.C_SIM); ax[2].set_ylabel("return episode (rata-rata 200 ep)")
    k = max(len(ep) // 150, 20)
    ex = ep.timesteps / 1e6
    ax[3].plot(ex, ep.length_s.rolling(k, min_periods=5).mean(), color=E.C_SIM, label="lama episode (s)")
    ax3 = ax[3].twinx()
    ax3.plot(ex, 100 * ep.fell.astype(float).rolling(k, min_periods=5).mean(), color=E.C_EQ, label="jatuh (%)")
    ax3.set_ylabel("episode jatuh (%)", color=E.C_EQ); ax3.grid(False); ax3.spines["right"].set_visible(True)
    ax[3].set_ylabel("lama episode (s)", color=E.C_SIM); ax[3].set_xlabel("langkah lingkungan (juta)")
    for e in st.get("level_log", []):
        if e.get("timesteps", 0) > 0:
            for a in ax:
                a.axvline(e["timesteps"] / 1e6, color="k", lw=0.5, alpha=0.3)
    E.save(fig, d / "training_curves.png")
    # ringkasan per jalur dan level
    rows = []
    for (tr, lv), g in ep.groupby(["track", "level"]):
        g = g[g.counts.astype(bool)] if "counts" in g else g
        tail = g.tail(200)
        col = f"{tr}_level"
        name = pg[pg[col] == lv][f"{tr}_name"].iloc[0] if col in pg and (pg[col] == lv).any() else ""
        row = dict(jalur=tr, level=int(lv), nama=name, episode=len(g), langkah_mulai=int(g.timesteps.iloc[0]),
                   langkah_akhir=int(g.timesteps.iloc[-1]), sukses_200_ep_terakhir=round(float(tail.success.mean()), 3),
                   jatuh_200_ep_terakhir=round(float(tail.fell.mean()), 3))
        if tr == "tangga" and "tau_peak" in tail:
            okk = tail[tail.success.astype(bool)]
            row.update(torsi_min_teori=round(float(tail.tau_min.mean()), 2),
                       torsi_puncak_saat_berhasil=round(float(okk.tau_peak.mean()), 2) if len(okk) else "",
                       condong_maks_deg=round(float(okk.tilt_max_deg.mean()), 1) if len(okk) else "")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(d / "level_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    for m in sys.argv[1:] or ["mission1", "mission2/ppo"]:
        if (E.OUT_ROOT / m / "progress.csv").exists():
            plot(m)

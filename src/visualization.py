from src.feature_engineering import file
import os

os.environ["MPLBACKEND"] = "Agg"


def plots():
    """Grafik untuk laporan A17."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    import pandas as pd, numpy as np

    def read(n):
        return pd.read_csv(file(n + ".csv"))

    a, b, c = "#006E66", "#DB703A", "#183555"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": c,
            "axes.edgecolor": "#b0bfca",
            "text.color": c,
            "xtick.color": c,
            "ytick.color": c,
        }
    )

    def fig():
        return plt.subplots(figsize=(8, 2.75), layout="constrained")

    def done(n):
        plt.savefig(file(n + ".png"), dpi=165)
        plt.close()

    d = read("customers")
    f, x = fig()
    v = d.M.sort_values().cumsum() / d.M.sum() * 100
    x.plot(np.linspace(0, 100, len(v) + 1), np.r_[0, v], color=a, lw=3)
    x.plot([0, 100], [0, 100], ls="--", color="#B9C5D1")
    x.set(
        xlabel="Pelanggan kumulatif, urut dari nilai terendah (%)",
        ylabel="Nilai belanja (%)",
    )
    share80 = np.interp(80, np.linspace(0, 100, len(v) + 1), np.r_[0, v])
    x.scatter(80, share80, color=b)
    x.text(38, 19, f"80% pelanggan menyumbang {share80:.1f}%".replace(".", ","))
    done("lorenz")
    f, x = fig()
    m = read("M3")
    xx = np.arange(5)
    for dx, col, label, color in [
        (-0.18, "common", "Silhouette pada RFM", a),
        (0.18, "stable", "ARI subsampel", c),
    ]:
        h = x.bar(xx + dx, m[col], 0.34, label=label, color=color)
        x.bar_label(
            h,
            labels=[f"{v:.3f}".replace(".", ",") for v in m[col]],
            fontsize=9,
            padding=2,
        )
    x.set_xticks(xx, m.features)
    x.set_ylim(0, 1.22)
    x.legend(ncols=2, loc="upper center", frameon=False)
    done("features")
    f, x = fig()
    z = read("diagnosis")
    x.hist(
        [z[z.label == k].sil for k in [1, 3, 2, 0]],
        bins=35,
        stacked=True,
        label=["Bernilai tinggi", "Berisiko", "Aktif sesekali", "Pasif"],
        color=[a, b, c, "#8CBFCC"],
    )
    x.axvline(0, ls="--", color="#a63023")
    x.set(xlabel="Silhouette per pelanggan", ylabel="Jumlah pelanggan")
    x.legend(frameon=False)
    done("boundary")
    f, x = fig()
    s = read("stress").groupby(["fraction", "sigma"]).ari.mean().unstack()
    for i, color in enumerate([a, c, b]):
        x.plot(
            s.index * 100,
            s.iloc[:, i],
            marker="o",
            color=color,
            label=("σ = " + str(s.columns[i])).replace(".", ","),
        )
    x.set(
        xlabel="Porsi data latih (%)",
        ylabel="Rata-rata ARI",
        xticks=[25, 50, 75, 100],
        ylim=(0.80, 1.01),
    )
    x.legend(frameon=False, ncols=3)
    done("robust")
    f, x = fig()
    g = read("grid")
    for name, color in [("KM", a), ("BK", b)]:
        r = g[(g.model == name) & (g.n_init == 20)].sort_values("k")
        x.errorbar(
            r.k,
            r.sil,
            yerr=r.sd,
            capsize=4,
            color=color,
            label="K-Means" if name == "KM" else "Bisecting K-Means",
            marker="o",
        )
    x.set(xlabel="Jumlah kelompok (K)", ylabel="Silhouette validasi")
    x.legend(frameon=False)
    done("tuning")
    f, x = fig()
    p = read("profile")
    xx = np.arange(4)
    for dx, vals, label, color in [
        (-0.18, p.n / p.n.sum(), "Pelanggan", c),
        (0.18, p.share, "Nilai belanja", a),
    ]:
        h = x.bar(xx + dx, vals * 100, 0.34, label=label, color=color)
        x.bar_label(h, labels=[f"{v:.1%}".replace(".", ",") for v in vals], padding=3)
    x.set_xticks(xx, ["Bernilai tinggi", "Berisiko", "Aktif sesekali", "Pasif"])
    x.set_ylim(0, 85)
    x.legend(frameon=False)
    x.set_ylabel("Persentase (%)")
    done("shares")


if __name__ == "__main__":
    plots()

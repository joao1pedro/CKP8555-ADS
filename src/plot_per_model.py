import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

def generate_paper_plots():
    df = pd.read_csv("artifacts_benchmark/analysis/benchmark_full_results.csv")
    out_dir = Path("artifacts_benchmark/analysis/plots_paper")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)

    g = sns.relplot(
        data=df, x="mean_actual_bitrate_kbps", y="map50", 
        hue="codec", style="codec", col="display_name", col_wrap=3,
        kind="line", markers=True, dashes=False, linewidth=2, markersize=8, errorbar=None,
        height=4, aspect=1.2
    )
    
    g.set_axis_labels("Bitrate Médio (kbps)", "mAP@50")
    g.set_titles("{col_name}")
    
    for ax in g.axes.flat:
        ax.set_xscale("log")
    
    g.fig.subplots_adjust(top=0.85)
    g.fig.suptitle("Curvas Taxa-Distorção por Modelo", fontsize=16)
    sns.move_legend(g, "center right", bbox_to_anchor=(1.05, 0.5))
    
    plt.savefig(out_dir / "1_rate_distortion.pdf", format="pdf", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df, x="fps_mean", y="map50", 
        hue="display_name", style="codec", s=120, alpha=0.8
    )
    plt.title("Trade-off: Throughput Computacional vs Qualidade")
    plt.xlabel("Quadros por Segundo (FPS)")
    plt.ylabel("mAP@50")
    plt.grid(True, linestyle='--', alpha=0.7) 
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.savefig(out_dir / "2_pareto_frontier.pdf", format="pdf", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.boxplot(
        data=df, x="display_name", y="latency_p99_ms", hue="codec", 
        linewidth=1.5, fliersize=4
    )
    plt.title("Distribuição da Latência P99 (Robustez das 5 Repetições)")
    plt.xlabel("Modelo")
    plt.ylabel("Latência P99 (ms)")
    
    plt.legend(title="Codec", bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.savefig(out_dir / "3_latency_variance.pdf", format="pdf", bbox_inches="tight")
    plt.close()

    print(f"Gráficos para o artigo gerados com sucesso em: {out_dir}")

if __name__ == "__main__":
    generate_paper_plots()
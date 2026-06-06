import pandas as pd

def find_best_configurations():
    df = pd.read_csv("artifacts_benchmark/analysis/benchmark_full_results.csv")
    
    grouped = df.groupby(['display_name', 'codec', 'configured_level']).agg({
        'compression_mode': 'first',
        'mean_actual_bitrate_kbps': 'mean',
        'map50': 'mean',
        'map50_95': 'mean',
        'fps_mean': 'mean',
        'latency_p99_ms': ['mean', 'std'],
        'gpu_mem_peak_mb': 'max'
    }).reset_index()
    
    grouped.columns = ['_'.join(col).strip('_') for col in grouped.columns.values]
    
    baseline_map = grouped['map50_mean'].max() * 0.90 # Tolerância de 10%
    filtered = grouped[grouped['map50_mean'] >= baseline_map].copy()
    
    best_fps = filtered.loc[filtered['fps_mean_mean'].idxmax()]
    best_map = filtered.loc[filtered['map50_mean'].idxmax()]
    
    # Eficiência = mAP50 * FPS
    filtered.loc[:, 'efficiency_score'] = filtered['map50_mean'] * filtered['fps_mean_mean']
    best_balanced = filtered.loc[filtered['efficiency_score'].idxmax()]

    base_cols = ['display_name', 'codec', 'compression_mode_first', 'configured_level', 'mean_actual_bitrate_kbps_mean', 'map50_mean', 'map50_95_mean']
    
    print("=== MELHOR QUALIDADE (mAP50 Máximo) ===")
    print(best_map[base_cols + ['latency_p99_ms_mean']])
    
    print("\n=== MAIOR THROUGHPUT (FPS Máximo mantendo 90% do mAP50) ===")
    print(best_fps[base_cols + ['fps_mean_mean', 'gpu_mem_peak_mb_max']])
    
    print("\n=== MELHOR CUSTO-BENEFÍCIO (Score de Eficiência) ===")
    print(best_balanced[base_cols + ['fps_mean_mean']])

if __name__ == "__main__":
    find_best_configurations()
import uuid, gc, time, yaml, shutil
import pandas as pd
import torch
import mlflow
from tqdm.auto import tqdm
from ultralytics import YOLO
from datetime import datetime
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import yaml
import json

from config import *
from utils import SystemMonitor, get_system_info, now_utc, ensure_dir, save_json, build_compressed_dataset, maybe_torch_sync, percentile_safe, mean_safe, std_safe, VisDroneFasterRCNNDataset

def collate_fn(batch): return tuple(zip(*batch))

def setup_environment():
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

def collate_fn(batch):
    return tuple(zip(*batch))

def benchmark_faster_rcnn(model, dataloader, device):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    metric.to(device)

    per_image_rows = []
    total_t0 = time.perf_counter()

    with torch.inference_mode():
        for images, targets in tqdm(dataloader, desc="Faster R-CNN"):
            batch_t0 = time.perf_counter()
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            preds = model(images)

            metric.update(preds, targets)

            batch_dt = (time.perf_counter() - batch_t0) * 1000.0
            per_image_rows.append({
                "batch_latency_ms": batch_dt,
                "batch_size": len(images),
            })

    total_dt = time.perf_counter() - total_t0
    metrics = metric.compute()

    out = {
        "map50": float(metrics["map_50"].item()),
        "map5095": float(metrics["map"].item()),
        "total_time_sec": total_dt,
        "fps": len(dataloader.dataset) / total_dt if total_dt > 0 else None,
    }
    return out, pd.DataFrame(per_image_rows)

def load_faster_rcnn_model(weights_path, num_classes, device):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def run_single_faster_rcnn_experiment(modelcfg, config, imagepaths):
    runid = f"{modelcfg['model_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    rundir = ensure_dir(RUNS_ROOT / runid)

    metadata = {
        "run_id": runid,
        "model_id": modelcfg["model_id"],
        "display_name": modelcfg["display_name"],
        "family": modelcfg["family"],
        "weights": modelcfg["weights"],
        "config": config,
        "system": get_system_info(),
        "startedatutc": now_utc(),
    }
    save_json(metadata, rundir / "run_metadata.json")

    model = load_faster_rcnn_model(
        weights_path=modelcfg["weights"],
        num_classes=modelcfg["num_classes"],
        device=config["device"],
    )

    dataset = VisDroneFasterRCNNDataset(
        img_dir=config["val_images_dir"],
        lbl_dir=config["val_labels_dir"],
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config["batchsize"],
        shuffle=False,
        num_workers=config["numworkers"],
        collate_fn=collate_fn,
    )

    monitor = SystemMonitor(interval=0.2)
    monitor.start()

    summary, per_img_df = benchmark_faster_rcnn(model, dataloader, config["device"])

    monitor.stop()
    sysdf = monitor.dataframe()
    if len(sysdf):
        sysdf.to_csv(rundir / "system_usage.csv", index=False)

    per_img_df.to_parquet(rundir / "per_image_metrics.parquet", index=False)

    final = {
        "run_id": runid,
        "model_id": modelcfg["model_id"],
        "display_name": modelcfg["display_name"],
        "family": modelcfg["family"],
        "weights": modelcfg["weights"],
        "status": "success",
        **summary,
        "finished_at_utc": now_utc(),
    }
    save_json(final, rundir / "summary_metrics.json")
    pd.DataFrame([final]).to_csv(rundir / "analysis_ready.csv", index=False)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final, rundir

def load_yolo_model(weights_path):
    model = YOLO(weights_path)
    return model

def benchmark_yolo_inference(model, image_paths, run_dir, config):
    warmup_n = min(config["warmup_images"], len(image_paths))
    measure_paths = image_paths

    if config["precision_mode"] == "fp16" and torch.cuda.is_available():
        half = True
    else:
        half = False

    # Warmup
    for img_path in tqdm(image_paths[:warmup_n], desc="Warmup", leave=False):
        _ = model.predict(
            source=str(img_path),
            imgsz=config["imgsz"],
            conf=config["conf"],
            iou=config["iou"],
            max_det=config["max_det"],
            device=config["device"],
            half=half,
            verbose=False,
            save=False
        )
    maybe_torch_sync()

    # Medição
    per_image_rows = []
    start_total = time.perf_counter()

    for img_path in tqdm(measure_paths, desc="Inferência", leave=False):
        maybe_torch_sync()
        t0 = time.perf_counter()

        results = model.predict(
            source=str(img_path),
            imgsz=config["imgsz"],
            conf=config["conf"],
            iou=config["iou"],
            max_det=config["max_det"],
            device=config["device"],
            half=half,
            verbose=False,
            save=False
        )

        maybe_torch_sync()
        dt = (time.perf_counter() - t0) * 1000.0

        n_det = 0
        if len(results) > 0 and hasattr(results[0], "boxes") and results[0].boxes is not None:
            n_det = int(len(results[0].boxes))

        per_image_rows.append({
            "image_path": str(img_path),
            "latency_ms": round(dt, 4),
            "num_detections": n_det
        })

    maybe_torch_sync()
    total_time_sec = time.perf_counter() - start_total

    per_image_df = pd.DataFrame(per_image_rows)
    per_image_df.to_parquet(run_dir / "per_image_metrics.parquet", index=False)

    latency_values = per_image_df["latency_ms"].tolist()
    fps_values = [1000.0 / x for x in latency_values if x > 0]

    summary = {
        "n_images": int(len(per_image_df)),
        "total_time_sec": round(total_time_sec, 4),
        "fps_mean": round(mean_safe(fps_values), 4) if fps_values else None,
        "latency_mean_ms": round(mean_safe(latency_values), 4),
        "latency_std_ms": round(std_safe(latency_values), 4),
        "latency_p50_ms": round(percentile_safe(latency_values, 50), 4),
        "latency_p95_ms": round(percentile_safe(latency_values, 95), 4),
        "latency_p99_ms": round(percentile_safe(latency_values, 99), 4),
    }
    return summary, per_image_df

def evaluate_yolo_quality(model, config):
    results = model.val(
        data=config["dataset_yaml"],
        split=config["split"],
        imgsz=config["imgsz"],
        batch=config["batch_size"],
        conf=config["conf"],
        iou=config["iou"],
        max_det=config["max_det"],
        device=config["device"],
        half=(config["precision_mode"] == "fp16" and torch.cuda.is_available()),
        verbose=False,
        plots=False,
        save_json=False
    )

    out = {
        "map50": None,
        "map50_95": None,
        "precision": None,
        "recall": None,
        "speed_preprocess_ms": None,
        "speed_inference_ms": None,
        "speed_postprocess_ms": None,
    }

    try:
        out["map50"] = float(results.box.map50)
        out["map50_95"] = float(results.box.map)
        out["precision"] = float(results.box.mp)
        out["recall"] = float(results.box.mr)
    except Exception:
        pass

    try:
        out["speed_preprocess_ms"] = float(results.speed["preprocess"])
        out["speed_inference_ms"] = float(results.speed["inference"])
        out["speed_postprocess_ms"] = float(results.speed["postprocess"])
    except Exception:
        pass

    return out

def run_yolo_compression_experiment(model_cfg, base_config, compression_config):
    all_runs = []

    modes = compression_config["compression_mode"]
    if isinstance(modes, str):
        modes = [modes]

    compression_mode = compression_config["compression_mode"]

    SHARED_COMPRESSED_DIR = ARTIFACTS_ROOT / "compressed_datasets"
    ensure_dir(SHARED_COMPRESSED_DIR)

    for compression_mode in modes:
        for codec in compression_config["codecs"]:
            levels = compression_config["compression_levels"][compression_mode][codec]

            for level in levels:
                expected_compressed_root = SHARED_COMPRESSED_DIR / f"compressed_val_{codec}_{compression_mode}_{level}"
                temp_yaml_path = expected_compressed_root / "data.yaml"
                summary_path = expected_compressed_root / "compression_summary.json"

                if expected_compressed_root.exists() and summary_path.exists():
                    with open(summary_path, "r", encoding="utf-8") as f:
                        compression_summary = json.load(f)
                    compressed_root = expected_compressed_root
                else:
                    temp_yaml_path, compressed_root, compression_summary, _ = build_compressed_dataset(
                        base_yaml_path=base_config["dataset_yaml"],
                        codec=codec,
                        compression_mode=compression_mode,
                        level=level,
                        run_dir=SHARED_COMPRESSED_DIR
                    )

                for rep in range(base_config["repetitions"]):
                    run_id = f"{model_cfg['model_id']}_{codec}_{compression_mode}_{level}_rep{rep+1}_{uuid.uuid4().hex[:8]}"
                    run_dir = ensure_dir(RUNS_ROOT / run_id)

                    print(f"\n=== {model_cfg['display_name']} | {codec} | {compression_mode}={level} | rep={rep+1} ===")

                    local_config = dict(base_config)
                    local_config["dataset_yaml"] = str(temp_yaml_path)

                    with open(temp_yaml_path, "r") as f:
                        tmp_cfg = yaml.safe_load(f)

                    image_dir = Path(tmp_cfg["path"]) / tmp_cfg["val"]
                    image_paths = sorted([
                        p for p in image_dir.iterdir()
                        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
                    ])

                    model = load_yolo_model(model_cfg["weights"])
                    monitor = SystemMonitor(interval=0.2)
                    monitor.start()

                    metadata = {
                        "run_id": run_id,
                        "model_id": model_cfg["model_id"],
                        "display_name": model_cfg["display_name"],
                        "codec": codec,
                        "compression_mode": compression_mode,
                        "configured_level": level,
                        "weights": model_cfg["weights"],
                        "config": local_config,
                        "compression_summary": compression_summary,
                        "system": get_system_info(),
                        "started_at_utc": now_utc(),
                    }
                    save_json(metadata, run_dir / "run_metadata.json")

                    with mlflow.start_run(run_name=run_id):
                        mlflow.log_params({
                            "run_id": run_id,
                            "model_id": model_cfg["model_id"],
                            "display_name": model_cfg["display_name"],
                            "codec": codec,
                            "compression_mode": compression_mode,
                            "configured_level": level,
                            "repetition": rep + 1,
                            "imgsz": local_config["imgsz"],
                            "device": local_config["device"],
                            "precision_mode": local_config["precision_mode"],
                        })

                        summary_infer, per_image_df = benchmark_yolo_inference(model, image_paths, run_dir, local_config)
                        quality = evaluate_yolo_quality(model, local_config)

                        monitor.stop()
                        sys_df = monitor.dataframe()
                        if len(sys_df) > 0:
                            sys_df.to_csv(run_dir / "system_usage.csv", index=False)

                        summary = {
                            "run_id": run_id,
                            "model_id": model_cfg["model_id"],
                            "display_name": model_cfg["display_name"],
                            "codec": codec,
                            "compression_mode": compression_mode,
                            "configured_level": level,
                            **compression_summary,
                            **summary_infer,
                            **quality,
                            "cpu_mean_pct": float(sys_df["cpu_percent"].mean()) if len(sys_df) else None,
                            "cpu_peak_pct": float(sys_df["cpu_percent"].max()) if len(sys_df) else None,
                            "ram_mean_gb": float(sys_df["ram_used_gb"].mean()) if len(sys_df) else None,
                            "ram_peak_gb": float(sys_df["ram_used_gb"].max()) if len(sys_df) else None,
                            "gpu_mem_mean_mb": float(sys_df["gpu_mem_allocated_mb"].dropna().mean()) if len(sys_df) and sys_df["gpu_mem_allocated_mb"].notna().any() else None,
                            "gpu_mem_peak_mb": float(sys_df["gpu_mem_allocated_mb"].dropna().max()) if len(sys_df) and sys_df["gpu_mem_allocated_mb"].notna().any() else None,
                            "finished_at_utc": now_utc(),
                        }

                        save_json(summary, run_dir / "summary_metrics.json")
                        pd.DataFrame([summary]).to_csv(run_dir / "analysis_ready.csv", index=False)

                        for k, v in summary.items():
                            if isinstance(v, (int, float)) and not pd.isna(v):
                                mlflow.log_metric(k, float(v))

                        mlflow.log_artifact(str(run_dir / "run_metadata.json"))
                        mlflow.log_artifact(str(run_dir / "summary_metrics.json"))
                        mlflow.log_artifact(str(run_dir / "analysis_ready.csv"))
                        
                        if (run_dir / "per_image_metrics.parquet").exists():
                            mlflow.log_artifact(str(run_dir / "per_image_metrics.parquet"))
                        if (run_dir / "system_usage.csv").exists():
                            mlflow.log_artifact(str(run_dir / "system_usage.csv"))
                        if (compressed_root / "compression_per_image.csv").exists():
                            mlflow.log_artifact(str(compressed_root / "compression_per_image.csv"))
                        if (compressed_root / "compression_summary.json").exists():
                            mlflow.log_artifact(str(compressed_root / "compression_summary.json"))

                    all_runs.append(summary)

                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if not compression_config.get("keep_compressed_dataset", False):
                    shutil.rmtree(compressed_root, ignore_errors=True)

    return pd.DataFrame(all_runs)

if __name__ == "__main__":
    setup_environment()
    all_results = []
    
    for model_cfg in MODELS:
        print(f"Executando pipeline para {model_cfg['display_name']}...")
        if model_cfg["family"] == "yolo":
            model_df = run_yolo_compression_experiment(model_cfg, YOLO_CONFIG, COMPRESSION_CONFIG)
        else:
            model_df, rundir = run_single_faster_rcnn_experiment(model_cfg, FRCNN_CONFIG)
        
        if isinstance(model_df, dict): model_df = pd.DataFrame([model_df])
        all_results.append(model_df)

    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    output_csv = ANALYSIS_ROOT / "benchmark_full_results.csv"

    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
        results_df = pd.concat([existing_df, results_df], ignore_index=True)

    results_df.to_csv(output_csv, index=False)
    print("Experimentos finalizados com sucesso!")
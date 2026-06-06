from pathlib import Path

SEED = 42
ROOT = Path.cwd()
DATASET_ROOT = ROOT / "datasets" / "visdrone"
DATA_YAML = DATASET_ROOT / "data.yaml"

ARTIFACTS_ROOT = ROOT / "artifacts_benchmark_cpu"
RUNS_ROOT = ARTIFACTS_ROOT / "raw_runs"
ANALYSIS_ROOT = ARTIFACTS_ROOT / "analysis"

#DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DEVICE = "cpu"
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow_benchmark.db'}"
MLFLOW_EXPERIMENT = "visdrone_system_benchmark_5-rep_cpu"

YOLO_CONFIG = {
    "dataset_yaml": str(DATA_YAML),
    "split": "val",
    "imgsz": 640,
    "batch_size": 1,
    "conf": 0.001,
    "iou": 0.5,
    "max_det": 300,
    "device": DEVICE,
    "warmup_images": 30,
    "measure_images": 200,
    "repetitions": 5,
    #"precision_mode": "fp16" if torch.cuda.is_available() else "fp32",
    "precision_mode": "fp32" # cpu
}

FRCNN_CONFIG = {
    "device": DEVICE,
    "batchsize": 1,
    "numworkers": 0,
    "val_images_dir": str(DATASET_ROOT / "images" / "val"),
    "val_labels_dir": str(DATASET_ROOT / "labels" / "val"),
}

COMPRESSION_CONFIG = {
    "compression_mode": ["CRF", "Bitrate"],
    "codecs": ["H.264", "H.265", "AV1"],
    "compression_levels": {
        "CRF": {
            "H.264": [23, 28, 32],
            "H.265": [28, 32, 36],
            "AV1": [32, 40, 48],
        },
        "Bitrate": {
            "H.264": [250, 500, 1000],
            "H.265": [200, 400, 800],
            "AV1": [150, 300, 600],
        }
    },
    "keep_compressed_dataset": True
}

MODELS = [
    {"model_id": "yolo26n", "family": "yolo", "display_name": "YOLO26-N", "weights": str(ROOT / "weights" / "yolo26n_visdrone.pt")},
    {"model_id": "yolo26s", "family": "yolo", "display_name": "YOLO26-S", "weights": str(ROOT / "weights" / "yolo26s_visdrone.pt")},
    {"model_id": "yolo26m", "family": "yolo", "display_name": "YOLO26-M", "weights": str(ROOT / "weights" / "yolo26m_visdrone.pt")},
    {"model_id": "yolo26l", "family": "yolo", "display_name": "YOLO26-L", "weights": str(ROOT / "weights" / "yolo26l_visdrone.pt")},
    {"model_id": "yolo26x", "family": "yolo", "display_name": "YOLO26-X", "weights": str(ROOT / "weights" / "yolo26x_visdrone.pt")},
]
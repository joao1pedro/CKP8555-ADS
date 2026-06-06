import os, time, json, psutil, socket, platform, subprocess, threading, cv2
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timezone
from pathlib import Path
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
import yaml
from tqdm import tqdm
import shutil
import concurrent.futures


def now_utc():
    return datetime.now(timezone.utc).isoformat()

def maybe_torch_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def percentile_safe(values, q):
    if len(values) == 0:
        return None
    return float(np.percentile(values, q))

def mean_safe(values):
    if len(values) == 0:
        return None
    return float(np.mean(values))

def std_safe(values):
    if len(values) == 0:
        return None
    return float(np.std(values))

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None

def get_system_info():
    info = {
        "timestamp_utc": now_utc(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 3),
        "git_commit": get_git_commit(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name": props.name,
            "gpu_total_memory_gb": round(props.total_memory / (1024**3), 3),
        })
    else:
        info.update({
            "gpu_name": None,
            "gpu_total_memory_gb": None,
        })
    return info

class SystemMonitor:
    def __init__(self, interval=0.2):
        self.interval = interval
        self._stop = False
        self.rows = []
        self.thread = None
        self.process = psutil.Process(os.getpid())

    def _gpu_mem_mb(self):
        if not torch.cuda.is_available():
            return None, None
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        return round(allocated, 3), round(reserved, 3)

    def _run(self):
        t0 = time.perf_counter()
        while not self._stop:
            vm = psutil.virtual_memory()
            cpu = psutil.cpu_percent(interval=None)
            rss_gb = self.process.memory_info().rss / (1024**3)
            gpu_alloc_mb, gpu_reserved_mb = self._gpu_mem_mb()
            self.rows.append({
                "t_sec": round(time.perf_counter() - t0, 4),
                "cpu_percent": cpu,
                "ram_used_gb": round(vm.used / (1024**3), 4),
                "ram_percent": vm.percent,
                "process_rss_gb": round(rss_gb, 4),
                "gpu_mem_allocated_mb": gpu_alloc_mb,
                "gpu_mem_reserved_mb": gpu_reserved_mb,
            })
            time.sleep(self.interval)

    def start(self):
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop = True
        if self.thread is not None:
            self.thread.join(timeout=2)

    def dataframe(self):
        return pd.DataFrame(self.rows)

def get_system_info():
    info = {
        "timestamp_utc": now_utc(), "hostname": socket.gethostname(),
        "platform": platform.platform(), "python_version": platform.python_version(),
        "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": props.name, "gpu_total_memory_gb": round(props.total_memory / (1024**3), 3)})
    return info

def build_compressed_dataset(base_yaml_path, codec, compression_mode, level, run_dir):
    compressor = FmpegCompressor()

    with open(base_yaml_path, "r") as f:
        data_cfg = yaml.safe_load(f)

    dataset_base = Path(data_cfg["path"]).resolve()
    val_subdir = data_cfg["val"]
    raw_images_dir = (dataset_base / val_subdir).resolve()

    if "images" in raw_images_dir.parts:
        parts = list(raw_images_dir.parts)
        parts[parts.index("images")] = "labels"
        raw_labels_dir = Path(*parts)
    else:
        raw_labels_dir = raw_images_dir.parent / "labels"

    compressed_root = Path(run_dir) / f"compressed_val_{codec}_{compression_mode}_{level}"
    compressed_images_dir = compressed_root / "images"
    compressed_labels_dir = compressed_root / "labels"

    compressed_images_dir.mkdir(parents=True, exist_ok=True)
    compressed_labels_dir.mkdir(parents=True, exist_ok=True)

    total_size_bytes = 0
    sampled_bitrates = []
    image_rows = []

    image_files = sorted([
        p for p in raw_images_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    def process_single_image(img_path):
        out_img = compressed_images_dir / img_path.name
        bitrate, size_bytes = compressor.compress_image(
            input_path=img_path,
            codec=codec,
            intensity_type=compression_mode,
            level=level,
            output_path=out_img
        )
        
        label_src = raw_labels_dir / f"{img_path.stem}.txt"
        if label_src.exists():
            shutil.copy2(label_src, compressed_labels_dir / label_src.name)
            
        row = {
            "image_name": img_path.name,
            "codec": codec,
            "compression_mode": compression_mode,
            "configured_level": level,
            "actual_bitrate_kbps": bitrate,
            "compressed_size_bytes": size_bytes
        }
        return bitrate, size_bytes, row

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_single_image, p) for p in image_files]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(image_files), desc=f"Compression {codec} {level}", leave=False):
            b, s_b, r = future.result()
            total_size_bytes += s_b
            if b > 0:
                sampled_bitrates.append(b)
            image_rows.append(r)

    temp_yaml_path = compressed_root / "data.yaml"
    temp_yaml = data_cfg.copy()
    temp_yaml["path"] = str(compressed_root)
    temp_yaml["val"] = "images"

    with open(temp_yaml_path, "w") as f:
        yaml.safe_dump(temp_yaml, f, sort_keys=False)

    compression_summary = {
        "codec": codec,
        "compression_mode": compression_mode,
        "configured_level": level,
        "mean_actual_bitrate_kbps": float(np.mean(sampled_bitrates)) if sampled_bitrates else 0.0,
        "total_compressed_size_bytes": int(total_size_bytes),
        "num_images": len(image_rows)
    }

    per_image_compression_df = pd.DataFrame(image_rows)
    per_image_compression_df.to_csv(compressed_root / "compression_per_image.csv", index=False)
    save_json(compression_summary, compressed_root / "compression_summary.json")

    return temp_yaml_path, compressed_root, compression_summary, per_image_compression_df

class SystemMonitor:
    def __init__(self, interval=0.2):
        self.interval, self._stop, self.rows = interval, False, []
        self.process = psutil.Process(os.getpid())

    def _gpu_mem_mb(self):
        if not torch.cuda.is_available(): return None, None
        return round(torch.cuda.memory_allocated() / (1024**2), 3), round(torch.cuda.memory_reserved() / (1024**2), 3)

    def _run(self):
        t0 = time.perf_counter()
        while not self._stop:
            vm, cpu = psutil.virtual_memory(), psutil.cpu_percent(interval=None)
            gpu_alloc, gpu_res = self._gpu_mem_mb()
            self.rows.append({
                "t_sec": round(time.perf_counter() - t0, 4), "cpu_percent": cpu,
                "ram_used_gb": round(vm.used / (1024**3), 4), "gpu_mem_allocated_mb": gpu_alloc
            })
            time.sleep(self.interval)

    def start(self): self._stop = False; self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()
    def stop(self): self._stop = True; self.thread.join(timeout=2)
    def dataframe(self): return pd.DataFrame(self.rows)

class FmpegCompressor:
    def __init__(self):
        self.codec_mapping = {
            "H.264": "libx264",
            "H.265": "libx265",
            "VP9": "libvpx-vp9",
            "AV1": "libaom-av1",
        }

    def estimate_bitrate(self, filepath, filesize):
        command = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", filepath
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        try:
            data = json.loads(result.stdout)
            duration = float(data["format"]["duration"])
            return ((filesize * 8) / duration) / 1000.0
        except Exception:
            return 0.0

    def compress_image(self, input_path, codec, intensity_type, level, output_path):
        ffmpeg_codec = self.codec_mapping[codec]
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_video = output_path.parent / f"temp_{time.perf_counter_ns()}.mkv"

        video_command = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-framerate", "25",
            "-i", str(input_path),
            "-c:v", ffmpeg_codec,
            "-g", "1",
        ]

        if codec == "AV1":
            video_command.extend(["-cpu-used", "6"])

        if intensity_type == "CRF":
            video_command.extend(["-crf", str(level)])
            if codec == "AV1":
                video_command.extend(["-b:v", "0"])
        elif intensity_type == "Bitrate":
            video_command.extend(["-b:v", f"{level}k"])

        video_command.extend([
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-t", "1",
            "-pix_fmt", "yuv420p",
            str(temp_video)
        ])

        subprocess.run(video_command, capture_output=True, text=True, check=True)

        filesize = temp_video.stat().st_size
        actual_bitrate = self.estimate_bitrate(str(temp_video), filesize)

        extract_command = [
            "ffmpeg", "-y",
            "-i", str(temp_video),
            "-vframes", "1",
            "-q:v", "2",
            str(output_path)
        ]
        subprocess.run(extract_command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        if temp_video.exists():
            temp_video.unlink()

        return actual_bitrate, filesize

class VisDroneFasterRCNNDataset(Dataset):
    def __init__(self, img_dir, lbl_dir):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.img_names = sorted([
            f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        lbl_path = os.path.join(self.lbl_dir, img_name.rsplit(".", 1)[0] + ".txt")

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        img = F.to_tensor(img)

        boxes, labels = [], []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    c, x, y, bw, bh = map(float, line.strip().split()[:5])
                    xmin = (x - bw / 2) * w
                    ymin = (y - bh / 2) * h
                    xmax = (x + bw / 2) * w
                    ymax = (y + bh / 2) * h
                    if xmax > xmin and ymax > ymin:
                        boxes.append([xmin, ymin, xmax, ymax])
                        labels.append(int(c) + 1)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        return img, target
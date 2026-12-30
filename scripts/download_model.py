import requests
from pathlib import Path

model_url = "https://huggingface.co/datasets/isp-uv-es/CloudSEN12Plus/resolve/main/demo/models/UNetMobV2_V1.pt"
models_dir = Path("models/pretrained")
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "UNetMobV2_V1.pt"
with requests.get(model_url, stream=True) as r:
    r.raise_for_status()
    with model_path.open("wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

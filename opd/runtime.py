"""Run-local paths and resource limits. Configure before importing torch."""

import hashlib
import json
import os
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("OPD_RESULTS", "/data/czy-opd-20261223"))
DATASET = Path("/home/czy/MAGI_train/dataset/train/gsm8k/gsm8k_train_prepared.jsonl")
TEACHER = Path("/data/qwen/Qwen3-8B")
STUDENT = Path("/data/qwen/Qwen3-0.6B")
LIMIT = 9_000_000_000
PAIRS = ("0,1", "2,3", "4,5")


def select_pair(pair):
    """Choose a physical pair in a fresh process before importing the GPU runners."""
    if pair not in PAIRS:
        raise ValueError("Allowed physical pairs are 0-1, 2-3 and 4-5")
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        raise RuntimeError("Cannot change CUDA devices in an active process")
    os.environ["OPD_PAIR"] = os.environ["CUDA_VISIBLE_DEVICES"] = pair
    configure()


def configure():
    sys.dont_write_bytecode = True
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    pair=os.environ.get("OPD_PAIR","0,1")
    if pair not in PAIRS or os.environ["CUDA_VISIBLE_DEVICES"] not in (pair,"0","1",""):
        raise RuntimeError("GPU visibility must match the selected physical pair")
    if os.environ["CUDA_DEVICE_ORDER"] != "PCI_BUS_ID":
        raise RuntimeError("Need PCI_BUS_ID device ordering")
    if not ROOT.resolve().is_relative_to("/data"):
        raise ValueError("Keep results and caches on the data volume")
    for key, value in {
        "HF_HOME": "hf", "TORCH_HOME": "torch", "TRITON_HOME": "triton",
        "XDG_CACHE_HOME": "xdg", "TRITON_CACHE_DIR": "triton/cache",
        "CUDA_CACHE_PATH": "cuda", "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "PYTHONPYCACHEPREFIX": "pycache", "MPLCONFIGDIR": "matplotlib",
    }.items():
        base=ROOT/"cache"
        if pair!="0,1":
            base=base/("gpu"+pair.replace(",",""))
        os.environ[key] = str(base / value)
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1", CUDA_CACHE_MAXSIZE="134217728")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    sys.path.insert(0, str(PROJECT / "third_party"))


def bytes_used():
    # Concurrent compilers and atomic JSON writers rename temporary files.
    total=0
    for base,_,files in os.walk(ROOT):
        for name in files:
            try:
                total+=os.stat(os.path.join(base,name)).st_size
            except FileNotFoundError:
                continue
    return total


def check_space():
    ROOT.mkdir(mode=0o700, exist_ok=True)
    if ROOT.is_symlink() or ROOT.stat().st_uid != os.getuid():
        raise ValueError(f"Unexpected output directory owner or symlink: {ROOT}")
    if bytes_used() >= LIMIT:
        raise RuntimeError("Artifact size reached the 9 GB safety threshold")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, record):
    return save_text(name, json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def save_text(name, content):
    check_space()
    path = ROOT / name
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Output path outside result directory")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if len(content.encode()) + bytes_used() > LIMIT:
        raise RuntimeError("Result too large for the disk budget")
    tmp.write_text(content)
    tmp.replace(path)
    print(f"Saved {path} ({path.stat().st_size} bytes)", flush=True)
    return path


def manifest():
    import torch
    import transformers
    import triton

    return dict(
        physical_devices=[int(i) for i in os.environ.get("CUDA_VISIBLE_DEVICES","").split(",") if i],
        versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                      triton=triton.__version__, cuda=torch.version.cuda),
        gpus=[dict(name=torch.cuda.get_device_name(i),
                   uuid=str(torch.cuda.get_device_properties(i).uuid),
                   free_mib=torch.cuda.mem_get_info(i)[0] // 2**20)
              for i in range(min(2, torch.cuda.device_count()))],
        inputs={str(p): digest(p) for p in
                (DATASET, *(d / f for d in (STUDENT, TEACHER)
                            for f in ("tokenizer.json", "config.json")))},
        sources={str(p.relative_to(PROJECT)): digest(p)
                 for folder in ("opd", "tests", "third_party")
                 for p in sorted((PROJECT / folder).rglob("*.py"))},
    )

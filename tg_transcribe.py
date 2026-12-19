#!/usr/bin/env python3
"""
Транскрипция чата Telegram (HTML-экспорт) в один текстовый файл.
Движок распознавания — openai-whisper.

  1. Разбирает все messages*.html из папки экспорта по порядку.
  2. Собирает текстовые сообщения.
  3. Находит голосовые (voice_messages/), кружки (round_video_messages/)
     и видео (video_files/) и прогоняет их через Whisper.
  4. Складывает всё в один .txt.

Сам определяет, на чём считать (CPU/GPU), какую модель взять и как
распараллелить. Всё переопределяется флагами.

Начните с этого:
    python tg_transcribe.py --doctor              # видит ли torch вашу видеокарту
    python tg_transcribe.py ./ChatExport --plan   # что и как будет считаться
    python tg_transcribe.py ./ChatExport -o chat.txt
"""

from __future__ import annotations

import os

# должно стоять до импорта torch/whisper
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import ctypes
import hashlib
import json
import platform
import re
import shutil
import signal
import sys
import time
import warnings
from concurrent.futures import (ProcessPoolExecutor, ThreadPoolExecutor,
                                as_completed)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from urllib.parse import unquote

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("Нет beautifulsoup4.  Установите:  pip install beautifulsoup4 lxml")


# ────────────────────────────────────────────────────────────────────────────
#  Константы
# ────────────────────────────────────────────────────────────────────────────

AV_DIRS = {
    "voice_messages": "голосовое",
    "round_video_messages": "кружок",
    "video_files": "видео",
}

OTHER_DIRS = {
    "photos": "фото", "stickers": "стикер", "files": "файл",
    "animations": "гифка", "video_thumbs": None,
}

MISSING_TITLES = {
    "voice message": "голосовое", "video message": "кружок",
    "video file": "видео", "audio file": "голосовое", "photo": "фото",
    "sticker": "стикер", "animation": "гифка", "file": "файл",
}

HALLUCINATIONS = (
    "субтитры сделал", "субтитры делал", "субтитры создавал",
    "субтитры подготовил", "редактор субтитров", "корректор",
    "продолжение следует", "спасибо за просмотр", "спасибо за внимание",
    "подписывайтесь на канал", "подпишись на канал", "ставьте лайки",
    "до новых встреч", "thanks for watching", "thank you for watching",
    "subscribe to my channel", "subtitles by", "amara org",
)

# vram  — сколько VRAM просит модель в fp16, ГБ (с запасом на активации)
# w16   — сам размер весов в fp16, ГБ
# act   — сколько VRAM добавляет одна запись в пакете, ГБ
# ram   — сколько ОЗУ ест один CPU-процесс, ГБ
# gpu_x / cpu_x — во сколько раз быстрее реального времени, грубо
MODELS: dict[str, dict] = {
    "tiny":     dict(vram=1.0, w16=0.1, act=0.05, ram=1.5, gpu_x=32, cpu_x=6.0),
    "base":     dict(vram=1.2, w16=0.2, act=0.07, ram=1.8, gpu_x=24, cpu_x=3.5),
    "small":    dict(vram=1.8, w16=0.5, act=0.10, ram=2.6, gpu_x=14, cpu_x=1.0),
    "medium":   dict(vram=3.5, w16=1.6, act=0.20, ram=5.0, gpu_x=7,  cpu_x=0.35),
    "turbo":    dict(vram=4.0, w16=1.7, act=0.30, ram=5.2, gpu_x=26, cpu_x=0.45),
    "large-v3": dict(vram=6.5, w16=3.1, act=0.35, ram=9.5, gpu_x=3, cpu_x=0.15),
}

# На GPU turbo почти не уступает large-v3 в точности и кратно быстрее.
GPU_PREF = ["turbo", "large-v3", "medium", "small", "base", "tiny"]
# На CPU всё, что больше small, превращает работу в многосуточную.
CPU_PREF = ["small", "base", "tiny"]

WHISPER_WINDOW = 30.0        # Whisper всегда считает окно в 30 секунд
RAM_RESERVE = 2.0
VRAM_RESERVE = 1.0
MAX_WORKERS = 8

# Пороги качества — те же, что внутри whisper.transcribe
LOGPROB_MIN = -1.0
NO_SPEECH_MAX = 0.6
COMPRESSION_MAX = 2.4

CACHE_NAME = ".transcribe_cache.json"
CACHE_VERSION = "w2"


# ────────────────────────────────────────────────────────────────────────────
#  Железо и диагностика
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class Hardware:
    system: str = ""
    machine: str = ""
    logical_cores: int = 1
    physical_cores: int = 1
    cores_source: str = ""
    ram_total: float = 0.0
    ram_free: float = 0.0
    ram_source: str = ""
    has_cuda: bool = False
    gpu_name: str = ""
    vram_total: float = 0.0
    vram_free: float = 0.0
    has_mps: bool = False
    torch_version: str = ""
    torch_cuda_build: str = ""     # None => CPU-сборка
    gpu_problem: str = ""          # человекочитаемая причина, почему GPU не виден


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _logical_cores() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except Exception:
            pass
    return max(1, os.cpu_count() or 1)


def _physical_cores(logical: int) -> tuple[int, str]:
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return max(1, int(n)), "psutil"
    except Exception:
        pass

    if sys.platform.startswith("linux"):
        try:
            pairs = set()
            for blk in open("/proc/cpuinfo", encoding="utf-8").read().split("\n\n"):
                d = {}
                for line in blk.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        d[k.strip()] = v.strip()
                if "core id" in d and "physical id" in d:
                    pairs.add((d["physical id"], d["core id"]))
            if pairs:
                return max(1, len(pairs)), "/proc/cpuinfo"
        except Exception:
            pass

    if sys.platform == "darwin":
        try:
            import subprocess
            out = subprocess.run(["sysctl", "-n", "hw.physicalcpu"],
                                 capture_output=True, text=True, timeout=5)
            n = int(out.stdout.strip())
            if n:
                return max(1, n), "sysctl"
        except Exception:
            pass

    if logical > 1:
        return max(1, logical // 2), "оценка: логических/2 (поставьте psutil)"
    return 1, "одно ядро"


def _ram() -> tuple[float, float, str]:
    GB = 1024 ** 3
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / GB, vm.available / GB, "psutil"
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / GB, st.ullAvailPhys / GB, "WinAPI"
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            info = {}
            for line in open("/proc/meminfo", encoding="utf-8"):
                k, _, v = line.partition(":")
                info[k.strip()] = int(v.strip().split()[0]) * 1024
            total = info.get("MemTotal", 0) / GB
            free = info.get("MemAvailable", info.get("MemFree", 0)) / GB
            if total:
                return total, free, "/proc/meminfo"
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            import subprocess
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True, timeout=5)
            total = int(out.stdout.strip()) / GB
            return total, total * 0.5, "sysctl (свободная — прикидка)"
        except Exception:
            pass
    return 0.0, 0.0, "не определилась"


def probe_hardware() -> Hardware:
    hw = Hardware(system=platform.system(), machine=platform.machine())
    hw.logical_cores = _logical_cores()
    hw.physical_cores, hw.cores_source = _physical_cores(hw.logical_cores)
    hw.ram_total, hw.ram_free, hw.ram_source = _ram()

    try:
        import torch
    except Exception as e:
        hw.gpu_problem = f"torch не импортируется ({type(e).__name__})"
        return hw

    hw.torch_version = getattr(torch, "__version__", "?")
    hw.torch_cuda_build = getattr(getattr(torch, "version", None), "cuda", None) or ""

    GB = 1024 ** 3
    try:
        if torch.cuda.is_available():
            hw.has_cuda = True
            props = torch.cuda.get_device_properties(0)
            hw.gpu_name = props.name
            hw.vram_total = props.total_memory / GB
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                hw.vram_free = free_b / GB
            except Exception:
                hw.vram_free = hw.vram_total * 0.9
        elif not hw.torch_cuda_build:
            hw.gpu_problem = ("установлена CPU-сборка torch — "
                              "она физически не умеет в видеокарту")
        else:
            hw.gpu_problem = (f"torch собран с CUDA {hw.torch_cuda_build}, "
                              f"но карту не видит: проверьте драйвер NVIDIA")
    except Exception as e:
        hw.gpu_problem = f"ошибка при опросе CUDA: {e}"

    try:
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            hw.has_mps = True
    except Exception:
        pass
    return hw


def doctor() -> None:
    """Диагностика окружения: почему не видно GPU и есть ли ffmpeg."""
    print("── Проверка окружения ─────────────────────────────────────")
    print(f"Python : {sys.version.split()[0]}  ({sys.executable})")

    ff = shutil.which("ffmpeg")
    print(f"ffmpeg : {ff or 'НЕ НАЙДЕН — Whisper не сможет открыть медиа'}")

    try:
        import torch
    except Exception as e:
        print(f"torch  : НЕ УСТАНОВЛЕН ({e})")
        print("\nУстановите:  pip install -U openai-whisper")
        return

    build = getattr(getattr(torch, "version", None), "cuda", None)
    print(f"torch  : {torch.__version__}")
    print(f"сборка : {'CUDA ' + build if build else 'CPU-only (без поддержки GPU)'}")

    avail = False
    try:
        avail = torch.cuda.is_available()
    except Exception as e:
        print(f"cuda   : ошибка опроса — {e}")
    print(f"cuda   : is_available() = {avail}")

    if avail:
        n = torch.cuda.device_count()
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {p.name}, {p.total_memory / 1024**3:.1f} ГБ, "
                  f"compute {p.major}.{p.minor}")
        print("\nВсё в порядке — скрипт будет считать на видеокарте.")
        return

    print("\n── Что делать ─────────────────────────────────────────────")
    if not build:
        print("У вас CPU-сборка PyTorch. Это самая частая причина: команда")
        print("  pip install openai-whisper")
        print("тянет torch с обычного PyPI, а там лежит сборка без CUDA.")
        print("\nПоставьте сборку с CUDA:")
        print("  pip uninstall -y torch torchvision torchaudio")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu124")
        print("\nАктуальную команду под вашу систему берите на "
              "https://pytorch.org/get-started/locally/")
    else:
        print(f"torch собран с CUDA {build}, но карту не видит. Проверьте:")
        print("  1. nvidia-smi — показывает ли он видеокарту")
        print("  2. драйвер NVIDIA не слишком старый для этой сборки CUDA")
        print("  3. запущены ли вы не внутри контейнера/WSL без проброса GPU")


# ────────────────────────────────────────────────────────────────────────────
#  Планирование
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class Plan:
    device: str = "cpu"
    model: str = "small"
    workers: int = 1
    threads: int = 4
    batch: int = 1
    io_threads: int = 2
    cores: int = 1
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def choose_device(requested: str, hw: Hardware, plan: Plan) -> str:
    req = requested.lower()

    if req == "cuda":
        if not hw.has_cuda:
            print(f"Запрошена CUDA, но torch её не видит: {hw.gpu_problem}")
            sys.exit("Запустите  python tg_transcribe.py --doctor")
        return "cuda"
    if req == "mps":
        if not hw.has_mps:
            sys.exit("Запрошен MPS, но torch его не видит.")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        plan.warnings.append("MPS в openai-whisper нестабилен; "
                             "при ошибках берите --device cpu")
        return "mps"
    if req == "cpu":
        if hw.has_cuda:
            plan.warnings.append(f"есть {hw.gpu_name}, но вы просили CPU — "
                                 f"это в разы медленнее")
        return "cpu"

    if hw.has_cuda:
        plan.notes.append(f"GPU {hw.gpu_name}, {hw.vram_total:.1f} ГБ VRAM")
        return "cuda"
    if hw.has_mps:
        plan.notes.append("есть Apple MPS, но в openai-whisper он ненадёжен — "
                          "беру CPU (принудительно: --device mps)")
        return "cpu"
    if hw.gpu_problem:
        plan.warnings.append(f"считаю на CPU: {hw.gpu_problem}. "
                             f"Подробности: --doctor")
    return "cpu"


def choose_model(requested: str, device: str, hw: Hardware, plan: Plan) -> str:
    req = requested.lower()

    if req != "auto":
        if req not in MODELS:
            plan.notes.append(f"модель «{req}» вне таблицы ресурсов — "
                              f"планирую по профилю medium")
            return req
        need = MODELS[req]
        if device == "cuda" and hw.vram_total and \
                need["vram"] > hw.vram_total - VRAM_RESERVE:
            plan.warnings.append(
                f"«{req}» просит ~{need['vram']:.0f} ГБ VRAM, на карте "
                f"{hw.vram_total:.1f} ГБ — ждите ошибку нехватки памяти")
        if device == "cpu" and MODELS[req]["cpu_x"] < 0.6:
            plan.warnings.append(
                f"«{req}» на CPU считает медленнее реального времени — "
                f"на большом чате это сутки")
        return req

    if device in ("cuda", "mps"):
        budget = (hw.vram_free or hw.vram_total) - VRAM_RESERVE
        for name in GPU_PREF:
            if MODELS[name]["vram"] <= budget:
                plan.notes.append(f"модель «{name}»: влезает в "
                                  f"{budget:.1f} ГБ VRAM")
                if name == "turbo" and MODELS["large-v3"]["vram"] <= budget:
                    plan.notes.append("large-v3 тоже поместится и чуть точнее, "
                                      "но кратно медленнее: --model large-v3")
                return name
        plan.warnings.append("VRAM мало даже под tiny — считаю на CPU")
        plan.device = "cpu"
        device = "cpu"

    budget = (hw.ram_free or hw.ram_total) - RAM_RESERVE
    for name in CPU_PREF:
        if MODELS[name]["ram"] <= budget:
            plan.notes.append(
                f"модель «{name}»: на CPU это разумный потолок по скорости "
                f"(medium и turbo здесь в 2-3 раза медленнее)")
            return name
    plan.warnings.append("свободного ОЗУ очень мало, беру tiny")
    return "tiny"


def _thread_gain(threads: int) -> float:
    """Ускорение одного процесса от числа потоков (база — 4).
    Хуже линейного: декодер Whisper авторегрессивный."""
    return (threads / 4.0) ** 0.6


def choose_batch(want: str, device: str, model: str, hw: Hardware,
                 beam: int, plan: Plan) -> int:
    """Сколько 30-секундных окон гнать через GPU за раз."""
    if device != "cuda":
        return 1
    if want.lower() in ("off", "0", "1"):
        plan.notes.append("пакетный режим выключен: считаем по одному файлу")
        return 1
    if want.lower() != "auto":
        try:
            return max(1, int(want))
        except ValueError:
            sys.exit("--batch принимает число, auto или off")

    prof = MODELS.get(model, MODELS["medium"])
    free = (hw.vram_free or hw.vram_total) - prof["w16"] - VRAM_RESERVE
    per_item = prof["act"] * max(1, beam)      # луч множит активации
    n = int(free // per_item) if per_item > 0 else 1
    n = max(1, min(n, 8))                      # выше отдача уже мала

    if n > 1:
        plan.notes.append(
            f"пакет по {n} записей: Whisper всё равно дополняет каждую до "
            f"30 секунд, и на батче видеокарта загружена куда плотнее")
    else:
        plan.warnings.append("VRAM хватает только на одну запись за раз")
    return n


def plan_jobs(want_jobs: str, want_threads: int, device: str, model: str,
              hw: Hardware, n_tasks: int, plan: Plan) -> tuple[int, int]:
    prof = MODELS.get(model, MODELS["medium"])
    plan.cores = hw.physical_cores

    if device != "cpu":
        threads = want_threads if want_threads > 0 else hw.physical_cores
        if want_jobs.isdigit() and int(want_jobs) > 1:
            plan.warnings.append("несколько процессов на одной видеокарте "
                                 "медленнее одного: они делят VRAM и очередь")
            return int(want_jobs), threads
        plan.notes.append("на GPU один процесс: параллелит сама видеокарта")
        return 1, threads

    budget = max(0.0, (hw.ram_free or hw.ram_total) - RAM_RESERVE)
    by_ram = int(budget * 0.85 // prof["ram"]) if prof["ram"] else 1
    by_tasks = max(1, n_tasks // 4)

    if by_ram < 1:
        plan.warnings.append(
            f"на «{model}» нужно ~{prof['ram']:.1f} ГБ на процесс, свободно "
            f"{budget:.1f} ГБ — рискуете уйти в своп")
        by_ram = 1

    if want_jobs != "auto":
        try:
            workers = max(1, int(want_jobs))
        except ValueError:
            sys.exit("--jobs принимает число или auto")
        threads = want_threads if want_threads > 0 else \
            max(1, hw.physical_cores // workers)
        if workers > by_ram:
            plan.warnings.append(
                f"{workers} × ~{prof['ram']:.1f} ГБ = ~{workers * prof['ram']:.0f} ГБ "
                f"ОЗУ при {budget:.1f} ГБ свободных — уйдёте в своп")
        if workers * threads > hw.physical_cores:
            plan.warnings.append(
                f"{workers}×{threads} = {workers * threads} потоков на "
                f"{hw.physical_cores} ядрах — будут толкаться")
        return workers, threads

    candidates = [max(1, min(want_threads, hw.physical_cores))] if want_threads > 0 \
        else [t for t in (1, 2, 3, 4, 6, 8) if t <= hw.physical_cores] or [1]

    best = None
    for t in candidates:
        w = min(max(1, hw.physical_cores // t), by_ram, by_tasks, MAX_WORKERS)
        score = w * _thread_gain(t)
        if best is None or score > best[0] + 1e-9:
            best = (score, w, t)
    _s, workers, threads = best

    if workers == 1:
        if want_threads <= 0:
            threads = max(threads, hw.physical_cores)
        plan.notes.append(f"один процесс на все {threads} ядра "
                          f"(по ОЗУ помещается {by_ram})")
    else:
        plan.notes.append(
            f"{workers} процесса(ов) × {threads} потока: по ядрам "
            f"{hw.physical_cores // threads}, по ОЗУ {by_ram}")
        plan.notes.append(f"~{workers * prof['ram']:.0f} ГБ ОЗУ под воркеры "
                          f"из {budget:.1f} ГБ доступных")
    return workers, threads


def build_plan(args, hw: Hardware, n_tasks: int) -> Plan:
    plan = Plan()
    plan.device = choose_device(args.device, hw, plan)
    plan.model = choose_model(args.model, plan.device, hw, plan)
    plan.workers, plan.threads = plan_jobs(
        args.jobs, args.threads, plan.device, plan.model, hw, n_tasks, plan)
    plan.batch = choose_batch(args.batch, plan.device, plan.model, hw,
                              args.beam_size, plan)
    plan.io_threads = args.io_threads if args.io_threads > 0 else \
        max(2, min(8, hw.physical_cores))
    return plan


def estimate_seconds(plan: Plan, effective_audio: float, beam: int) -> float:
    prof = MODELS.get(plan.model, MODELS["medium"])
    beam_penalty = 1.0 if beam <= 1 else (1.0 + 0.35 * (beam - 1))

    if plan.device != "cpu":
        rate = prof["gpu_x"]
        if plan.batch > 1:                      # батч грузит GPU плотнее
            rate *= min(3.0, 1.0 + 0.45 * (plan.batch - 1) ** 0.5)
        return effective_audio * beam_penalty / max(rate, 0.01)

    used = min(plan.workers * plan.threads, max(1, plan.cores))
    eff_workers = max(1.0, used / max(1, plan.threads))
    rate = prof["cpu_x"] * _thread_gain(plan.threads) * eff_workers
    return effective_audio * beam_penalty / max(rate, 0.01)
# ────────────────────────────────────────────────────────────────────────────
#  Модель сообщения
# ────────────────────────────────────────────────────────────────────────────

class Message:
    __slots__ = ("dt", "time_str", "sender", "text", "media_path",
                 "media_kind", "media_dur", "media_missing", "note",
                 "transcript", "forwarded_from")

    def __init__(self):
        self.dt: datetime | None = None
        self.time_str: str = ""
        self.sender: str = ""
        self.text: str = ""
        self.media_path: str | None = None   # относительный путь
        self.media_kind: str | None = None   # голосовое / кружок / видео
        self.media_dur: str = ""
        self.media_missing: bool = False
        self.note: str = ""                  # [фото], [стикер] и т.п.
        self.transcript: str = ""            # СЫРОЙ вывод Whisper
        self.forwarded_from: str = ""        # автор оригинала, если переслано


# ────────────────────────────────────────────────────────────────────────────
#  Парсинг HTML
# ────────────────────────────────────────────────────────────────────────────

def make_soup(path: Path) -> BeautifulSoup:
    html = path.read_text(encoding="utf-8", errors="replace")
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


def node_text(el) -> str:
    """Текст элемента с сохранением переносов строк и alt у эмодзи."""
    if el is None:
        return ""
    for br in el.find_all("br"):
        br.replace_with("\n")
    for img in el.find_all("img"):
        img.replace_with(img.get("alt", ""))
    txt = el.get_text()
    lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in txt.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def parse_dt(date_div) -> tuple[datetime | None, str]:
    """Из <div class="date" title="27.08.2026 16:15:23 UTC+03:00"> -> datetime."""
    if date_div is None:
        return None, ""
    title = (date_div.get("title") or "").strip()
    m = re.match(r"(\d{2})\.(\d{2})\.(\d{4})\s+(\d{2}):(\d{2}):(\d{2})", title)
    if m:
        d, mo, y, h, mi, s = map(int, m.groups())
        try:
            return datetime(y, mo, d, h, mi, s), f"{h:02d}:{mi:02d}"
        except ValueError:
            pass
    return None, node_text(date_div)


def in_forwarded(el) -> bool:
    """Лежит ли элемент внутри блока пересланного сообщения."""
    for parent in el.parents:
        cls = parent.get("class") or []
        if "forwarded" in cls:
            return True
        if "message" in cls:
            return False
    return False


def find_media(div) -> tuple[str | None, str | None, str, bool, str]:
    """
    Ищет вложение внутри сообщения.
    Возвращает (путь, kind_для_транскрипции, длительность, не_скачано, пометка)
    """
    for tag in div.find_all(["a", "video", "source", "audio", "img"]):
        raw = tag.get("href") or tag.get("src")
        if not raw:
            continue
        raw = unquote(raw.strip())
        if raw.startswith(("#", "http://", "https://", "data:", "mailto:")):
            continue
        parts = raw.replace("\\", "/").split("/")
        top = parts[0]

        if top == "video_thumbs" or "_thumb" in parts[-1]:
            continue

        if top in AV_DIRS:
            kind = AV_DIRS[top]
            dur = ""
            for scope in (tag, div):
                for cls in ("description", "video_duration", "duration"):
                    for node in (scope.find_all(class_=cls)
                                 if hasattr(scope, "find_all") else []):
                        cand = node_text(node)
                        if re.fullmatch(r"\d{1,2}(:\d{2}){1,2}", cand):
                            dur = cand
                            break
                    if dur:
                        break
                if dur:
                    break
            status = tag.find(class_="status") if hasattr(tag, "find") else None
            missing = bool(status and "not included" in node_text(status).lower())
            return raw, kind, dur, missing, ""

        if top in OTHER_DIRS and OTHER_DIRS[top]:
            return None, None, "", False, OTHER_DIRS[top]

    # медиа, которое не скачали: Telegram рисует его <div>'ом, без ссылки
    media = div.find(class_="media_wrap")
    if media:
        title = media.find(class_="title")
        label = node_text(title).lower() if title else ""
        kind = MISSING_TITLES.get(label)
        if kind in AV_DIRS.values():
            return None, kind, "", True, ""
        return None, None, "", False, kind or "медиа не скачано"

    return None, None, "", False, ""


def parse_file(path: Path, carry_sender: str) -> tuple[list[Message], str]:
    """Разбирает один messages*.html. carry_sender — автор последнего сообщения."""
    soup = make_soup(path)
    out: list[Message] = []
    last_sender = carry_sender

    for div in soup.find_all("div", class_="message"):
        cls = div.get("class") or []
        if "service" in cls:
            continue

        msg = Message()
        msg.dt, msg.time_str = parse_dt(div.find(class_="date"))

        # автор: первый from_name вне блока "пересланное"
        sender = ""
        for fn in div.find_all(class_="from_name"):
            for sp in fn.find_all(class_="details"):
                sp.decompose()          # внутри from_name бывает дата
            if in_forwarded(fn):
                if not msg.forwarded_from:
                    msg.forwarded_from = node_text(fn)
            elif not sender:
                sender = node_text(fn)
        if not sender:                       # "joined" — склеенное сообщение
            sender = last_sender
        msg.sender = sender or "Неизвестный"
        last_sender = msg.sender

        text_div = div.find(class_="text")
        if text_div:
            msg.text = node_text(text_div)

        (msg.media_path, msg.media_kind, msg.media_dur,
         msg.media_missing, msg.note) = find_media(div)

        if msg.text or msg.media_path or msg.media_kind or msg.note:
            out.append(msg)

    return out, last_sender


def sort_key(p: Path) -> int:
    m = re.search(r"messages(\d*)\.html$", p.name)
    if not m:
        return 10**9
    return int(m.group(1)) if m.group(1) else 1


def collect_messages(chat_dir: Path) -> list[Message]:
    files = sorted(chat_dir.glob("messages*.html"), key=sort_key)
    if not files:
        sys.exit(f"В «{chat_dir}» не найдено ни одного messages*.html")

    all_msgs: list[Message] = []
    carry = ""
    for f in files:
        msgs, carry = parse_file(f, carry)
        print(f"  {f.name:20s} -> {len(msgs):6d} сообщений")
        all_msgs.extend(msgs)
    return all_msgs




# ────────────────────────────────────────────────────────────────────────────
#  Чистка вывода Whisper
# ────────────────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    s = re.sub(r"[^\w\sа-яёА-ЯЁ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def clean_transcript(text: str) -> tuple[str, bool]:
    """Убирает артефакты Whisper. -> (текст, выброшено_ли_целиком)"""
    if not text or not text.strip():
        return "", False

    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    kept: list[str] = []
    prev, run = None, 0
    for p in parts:
        n = _norm(p)
        if n and n == prev:
            run += 1
            if run >= 2:
                continue
        else:
            prev, run = n, 0
        kept.append(p)
    text = " ".join(kept).strip()

    low = _norm(text)
    if "субтитр" in low and any(w in low for w in (
            "редактор", "корректор", "сделал", "делал",
            "создавал", "подготовил", "перевод")):
        return "", True
    for h in HALLUCINATIONS:
        if low.startswith(h) and len(low) <= len(h) + 25:
            return "", True
    return text, False


def dur_to_sec(s: str) -> float:
    if not s:
        return 0.0
    try:
        total = 0
        for chunk in s.split(":"):
            total = total * 60 + int(chunk)
        return float(total)
    except ValueError:
        return 0.0


def weight(dur: float) -> float:
    return max(WHISPER_WINDOW, dur or WHISPER_WINDOW)


def human(sec: float) -> str:
    if sec != sec or sec in (float("inf"), float("-inf")):
        return "?"
    m, s = divmod(int(max(0, sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# ────────────────────────────────────────────────────────────────────────────
#  Кэш
# ────────────────────────────────────────────────────────────────────────────

def file_sig(path: Path) -> str:
    """Подпись содержимого: переживает переэкспорт с новыми именами файлов."""
    h = hashlib.sha1()
    size = path.stat().st_size
    h.update(str(size).encode())
    chunk = 128 * 1024
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if size > 2 * chunk:
            f.seek(-chunk, os.SEEK_END)
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, str] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}
        self._dirty = 0
        self.migrated = 0

    @staticmethod
    def key(model: str, lang: str, sig: str) -> str:
        return f"{CACHE_VERSION}|{model}|{lang}|{sig}"

    def get(self, k):
        return self.data.get(k)

    def get_legacy(self, model: str, lang: str, rel: str, size: int):
        """Ключи прошлых версий: не терять уже посчитанное."""
        for old in (f"w1|{model}|{lang}|{rel}|{size}",
                    f"openai|{model}|{rel}|{size}",
                    f"faster|{model}|{rel}|{size}"):
            v = self.data.get(old)
            if v is not None:
                return v
        return None

    def put(self, k, v):
        self.data[k] = v
        self._dirty += 1
        if self._dirty >= 20:
            self.save()

    def adopt(self, k, v):
        """Перенести найденный старый результат под новый ключ."""
        if k not in self.data:
            self.data[k] = v
            self.migrated += 1
            self._dirty += 1

    def save(self):
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            tmp.replace(self.path)
            self._dirty = 0
        except Exception as e:
            print(f"  ! не удалось записать кэш: {e}")


# ────────────────────────────────────────────────────────────────────────────
#  Воркеры
# ────────────────────────────────────────────────────────────────────────────

_W: dict = {}


def _probe_dtype(model, opts: dict, device: str) -> tuple[object, dict, str]:
    """
    Подбирает рабочую комбинацию «тип весов + fp16» на секунде тишины.

    У разных связок torch/whisper/драйвер она разная, и ошибка вылезает
    не при загрузке модели, а на первом же файле. Дешевле проверить сразу,
    чем уронить тринадцать тысяч файлов подряд.
    """
    import numpy as np

    probe = np.zeros(16000, dtype=np.float32)
    quiet = dict(opts)
    quiet["verbose"] = None

    variants = [(None, opts.get("fp16", False), "как загрузилась")]
    if device != "cpu":
        variants += [("half", True, "веса fp16"), ("float", False, "всё в fp32")]
    else:
        variants += [("float", False, "всё в fp32")]

    last = ""
    for cast, fp16, label in variants:
        try:
            if cast == "half":
                model = model.half()
            elif cast == "float":
                model = model.float()
            trial = dict(quiet)
            trial["fp16"] = fp16
            model.transcribe(probe, **trial)
            out = dict(opts)
            out["fp16"] = fp16
            return model, out, label
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            continue

    raise RuntimeError(
        f"ни одна комбинация типов не заработала. Последняя ошибка — {last}. "
        f"Попробуйте --device cpu или переустановите torch: --doctor")


def init_worker(cfg: dict) -> None:
    """Один раз в каждом процессе, до первой задачи."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    n = str(cfg["threads"])
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = n

    import torch
    import whisper

    torch.set_num_threads(cfg["threads"])
    model = whisper.load_model(cfg["model"], device=cfg["device"],
                               download_root=cfg["download_root"] or None)

    model, opts, how = _probe_dtype(model, cfg["opts"], cfg["device"])
    if cfg.get("announce"):
        print(f"Проверка на тишине пройдена: {how}, fp16={opts['fp16']}")

    _W["model"] = model
    _W["opts"] = opts


def do_one(task: tuple[str, str]) -> tuple[str, str, str]:
    key, path = task
    try:
        res = _W["model"].transcribe(path, **_W["opts"])
        return key, (res.get("text") or "").strip(), ""
    except Exception as e:
        return key, "", f"{type(e).__name__}: {e}"


def make_worker_cfg(args, plan: Plan) -> dict:
    lang = args.language.lower()
    return dict(
        model=plan.model,
        device=plan.device,
        threads=plan.threads,
        download_root=args.download_root,
        opts=dict(
            language=None if lang in ("auto", "none", "") else args.language,
            task="translate" if args.translate else "transcribe",
            beam_size=args.beam_size if args.beam_size > 1 else None,
            best_of=args.best_of if args.beam_size <= 1 else None,
            condition_on_previous_text=args.condition_on_previous,
            initial_prompt=args.initial_prompt or None,
            fp16=plan.device != "cpu",
            verbose=None,       # False всё равно рисует tqdm-полоску на файл
        ),
        announce=True,
    )


# ────────────────────────────────────────────────────────────────────────────
#  Прогон: CPU (процессы) и GPU (пакеты)
# ────────────────────────────────────────────────────────────────────────────

class Progress:
    """Прогресс по секундам звука, а не по числу файлов."""

    def __init__(self, total_weight: float, total_files: int):
        self.total = max(total_weight, 1e-9)
        self.total_files = total_files
        self.done_weight = 0.0
        self.done_files = 0
        self.started = time.time()

    def tick(self, w: float) -> tuple[float, float]:
        self.done_weight += w
        self.done_files += 1
        elapsed = time.time() - self.started
        frac = self.done_weight / self.total
        eta = (elapsed / frac - elapsed) if frac > 1e-9 else 0.0
        return frac, eta

    def line(self, frac: float, eta: float, kind: str, text: str) -> str:
        preview = (text or "—")[:52].replace("\n", " ")
        return (f"[{self.done_files}/{self.total_files}] {frac * 100:5.1f}%  "
                f"ост.~{human(eta)}  {kind}: {preview}")


class AbortRun(Exception):
    """Остановка прогона: дальше продолжать бессмысленно."""


class Sink:
    """Приём готового результата: раскладка по сообщениям, кэш, прогресс."""

    STORM = 20          # столько одинаковых ошибок подряд — и мы останавливаемся

    def __init__(self, cache, prog, key2msgs, weights, paths):
        self.cache, self.prog = cache, prog
        self.key2msgs, self.weights, self.paths = key2msgs, weights, paths
        self.errors = 0
        self.no_audio = 0
        self.on_flush = None        # чем обновлять .txt по ходу дела
        self.flush_every = 0
        self._since_flush = 0
        self._last_err = ""
        self._run = 0
        self._seen: dict[str, int] = {}

    def emit(self, key: str, text: str, err: str) -> None:
        if err:
            short = err.split("\n")[0][:120]
            if "does not contain any stream" in err or "Output file does not" in err:
                self.no_audio += 1          # стикер или видео без звука — не ошибка
            else:
                self.errors += 1
                n = self._seen.get(short, 0) + 1
                self._seen[short] = n
                if n <= 3:
                    print(f"  ! {Path(self.paths[key]).name}: {short}")
                elif n == 4:
                    print(f"  ! (эта ошибка повторяется, дальше молчу)")

                if short == self._last_err:
                    self._run += 1
                else:
                    self._last_err, self._run = short, 1

                if self._run >= self.STORM:
                    raise AbortRun(short)

        else:
            self._last_err, self._run = "", 0

        for m in self.key2msgs[key]:
            m.transcript = text
        self.cache.put(key, text)
        frac, eta = self.prog.tick(self.weights[key])
        shown, _ = clean_transcript(text)
        kind = self.key2msgs[key][0].media_kind or "медиа"
        print(self.prog.line(frac, eta, kind, shown))

        self._since_flush += 1
        if self.flush_every and self._since_flush >= self.flush_every:
            self._since_flush = 0
            if self.on_flush:
                try:
                    self.on_flush(quiet=True)
                except Exception as e:
                    print(f"  ! не удалось обновить файл: {e}")


def run_serial(tasks, cfg, sink) -> int:
    init_worker(cfg)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    for key, path in tasks:
        k, text, err = do_one((key, path))
        sink.emit(k, text, err)
    return sink.errors


def run_parallel(tasks, cfg, sink, workers: int) -> int:
    ctx = get_context("spawn")          # fork + torch = плохая идея
    cfg = dict(cfg); cfg["announce"] = False      # иначе печатают все воркеры
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=init_worker, initargs=(cfg,))
    print(f"Поднимаю {workers} процесса(ов), каждый грузит модель "
          f"«{cfg['model']}» — первые секунд 20 будет тихо…")

    def cleanup(hard: bool) -> None:
        procs = list((getattr(ex, "_processes", None) or {}).values())
        ex.shutdown(wait=not hard, cancel_futures=hard)
        if not hard:
            return
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.join(timeout=2)
                if p.is_alive():
                    p.kill()
            except Exception:
                pass

    try:
        futures = {ex.submit(do_one, t): t for t in tasks}
        for fut in as_completed(futures):
            try:
                key, text, err = fut.result()
            except BrokenProcessPool:
                print("\n! Процесс-воркер умер — почти всегда это нехватка ОЗУ.")
                print(f"  Возьмите --jobs {max(1, workers - 1)} или модель полегче.")
                print("  Посчитанное сохранено, можно просто перезапустить.")
                cleanup(hard=True)
                return sink.errors + 1
            except Exception as e:
                sink.errors += 1
                print(f"  ! задача не выполнилась: {type(e).__name__}: {e}")
                continue
            sink.emit(key, text, err)
    except KeyboardInterrupt:
        print("\nПрервано — гашу процессы и сохраняю то, что успели…")
        cleanup(hard=True)
    except AbortRun:
        cleanup(hard=True)
        raise
    else:
        cleanup(hard=False)
    return sink.errors


def run_gpu(tasks, cfg, sink, batch: int, io_threads: int) -> int:
    """
    Пакетный прогон на видеокарте.

    Whisper всё равно дополняет каждую запись до 30 секунд, поэтому короткие
    голосовые стоят столько же, сколько тридцатисекундные. При batch=1
    видеокарта простаивает; гоняя по N окон разом, мы забиваем её работой.

    Всё, что вызывает сомнения (тишина, зацикливание, низкая уверенность),
    пересчитывается обычным полным путём. Любая ошибка пакетного режима
    отключает его насовсем, и работа продолжается по одному файлу.
    """
    init_worker(cfg)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    import torch
    import whisper

    model = _W["model"]
    o = _W["opts"]
    param = next(model.parameters())
    device, dtype = param.device, param.dtype
    n_mels = getattr(model.dims, "n_mels", 80)
    n_samples = getattr(whisper.audio, "N_SAMPLES", 480000)

    dec_opts = whisper.DecodingOptions(
        task=o["task"], language=o["language"], without_timestamps=True,
        fp16=(dtype == torch.float16), beam_size=o["beam_size"],
        prompt=o["initial_prompt"],
    )

    state = {"on": batch > 1}
    paths = sink.paths

    def full(key):
        return do_one((key, paths[key]))

    def decode_batch(buf):
        mels = torch.stack([
            whisper.log_mel_spectrogram(whisper.pad_or_trim(a), n_mels)
            for _, a in buf
        ]).to(device=device, dtype=dtype)
        res = whisper.decode(model, mels, dec_opts)
        if not isinstance(res, list):
            res = [res]

        out = []
        for (key, _a), r in zip(buf, res):
            silence = (getattr(r, "no_speech_prob", 0.0) > NO_SPEECH_MAX
                       and getattr(r, "avg_logprob", 0.0) < LOGPROB_MIN)
            shaky = (getattr(r, "avg_logprob", 0.0) < LOGPROB_MIN
                     or getattr(r, "compression_ratio", 0.0) > COMPRESSION_MAX)
            if silence:
                out.append((key, "", ""))
            elif shaky:
                out.append(full(key))       # перепроверяем полным путём
            else:
                out.append((key, (r.text or "").strip(), ""))
        return out

    def decode_safe(buf):
        try:
            return decode_batch(buf)
        except Exception as e:
            oom = "out of memory" in str(e).lower()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if oom and len(buf) > 1:
                half = len(buf) // 2
                print(f"  · не хватило VRAM, дроблю пакет до {half}")
                return decode_safe(buf[:half]) + decode_safe(buf[half:])
            state["on"] = False
            print(f"  ! пакетный режим отключён ({type(e).__name__}: {e}); "
                  f"дальше по одному файлу")
            return [full(k) for k, _ in buf]

    pool = ThreadPoolExecutor(max_workers=max(1, io_threads))
    futs: dict[str, object] = {}
    order = [k for k, _ in tasks]
    ptr = 0
    ahead = max(2, batch * 2)

    def prefetch():
        nonlocal ptr
        while ptr < len(tasks) and len(futs) < ahead:
            k, p = tasks[ptr]
            futs[k] = pool.submit(whisper.load_audio, p)
            ptr += 1

    long_keys: list[str] = []
    i = 0
    try:
        while i < len(order):
            if not state["on"]:
                break
            prefetch()
            buf = []
            for k in order[i:i + batch]:
                f = futs.pop(k, None)
                try:
                    audio = f.result() if f else whisper.load_audio(paths[k])
                except Exception as e:
                    sink.emit(k, "", f"аудио не читается: {e}")
                    continue
                if len(audio) > n_samples:
                    long_keys.append(k)     # длиннее 30 с — обычным путём
                    continue
                buf.append((k, audio))
            if buf:
                for key, text, err in decode_safe(buf):
                    sink.emit(key, text, err)
            i += batch

        # хвост: длинные записи и всё оставшееся, если пакет отключился
        rest = long_keys + [k for k in order[i:] if k not in long_keys]
        for k in rest:
            futs.pop(k, None)
            key, text, err = full(k)
            sink.emit(key, text, err)
    except KeyboardInterrupt:
        print("\nПрервано — сохраняю то, что успели…")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return sink.errors


# ────────────────────────────────────────────────────────────────────────────
#  Вывод
# ────────────────────────────────────────────────────────────────────────────

def render(messages: list[Message], show_dates: bool, show_notes: bool,
           keep_artifacts: bool) -> tuple[str, int]:
    lines: list[str] = []
    cur_date = None
    dropped = 0

    for m in messages:
        if show_dates and m.dt and m.dt.date() != cur_date:
            cur_date = m.dt.date()
            if lines:
                lines.append("")
            lines.append(f"───── {cur_date.strftime('%d.%m.%Y')} ─────")
            lines.append("")

        head = f"[{m.time_str}] {m.sender}:" if m.time_str else f"{m.sender}:"
        body_parts: list[str] = []

        if m.forwarded_from and show_notes:
            body_parts.append(f"[переслано от: {m.forwarded_from}]")

        if m.media_kind:
            dur = f", {m.media_dur}" if m.media_dur else ""
            tag = f"[{m.media_kind}{dur}]"
            if keep_artifacts:
                txt, killed = m.transcript, False
            else:
                txt, killed = clean_transcript(m.transcript)
            if killed:
                dropped += 1
            if m.media_missing:
                body_parts.append(f"{tag} (файл не скачан)")
            elif txt:
                body_parts.append(f"{tag} {txt}")
            else:
                body_parts.append(f"{tag} (речь не распознана)")
        elif m.note and show_notes:
            body_parts.append(f"[{m.note}]")

        if m.text:
            body_parts.append(m.text)
        if not body_parts:
            continue

        body = "\n".join(body_parts)
        if "\n" in body:
            lines.append(head)
            lines.extend("    " + ln for ln in body.split("\n"))
        else:
            lines.append(f"{head} {body}")

    return "\n".join(lines) + "\n", dropped


def print_report(hw: Hardware, plan: Plan, n_tasks: int, eff_audio: float,
                 raw_audio: float, beam: int) -> None:
    print("┌─ Железо")
    print(f"│  Система : {hw.system} / {hw.machine}")
    print(f"│  Ядра    : {hw.physical_cores} физ., {hw.logical_cores} лог. "
          f"({hw.cores_source})")
    print(f"│  ОЗУ     : {hw.ram_total:.1f} ГБ всего, {hw.ram_free:.1f} ГБ "
          f"свободно ({hw.ram_source})")
    if hw.has_cuda:
        print(f"│  GPU     : {hw.gpu_name}, {hw.vram_total:.1f} ГБ VRAM "
              f"({hw.vram_free:.1f} свободно)")
    else:
        print(f"│  GPU     : не используется — {hw.gpu_problem or 'не найден'}")

    print("├─ План")
    print(f"│  Устройство : {plan.device}")
    print(f"│  Модель     : {plan.model}")
    if plan.device == "cpu":
        print(f"│  Процессы   : {plan.workers} × {plan.threads} потока")
    else:
        print(f"│  Пакет      : {plan.batch} записей за раз, "
              f"{plan.io_threads} потока на чтение аудио")
    print(f"│  Поиск      : {'жадный' if beam <= 1 else f'луч {beam}'}")
    for n in plan.notes:
        print(f"│    · {n}")

    print("├─ Объём работы")
    print(f"│  Файлов          : {n_tasks}")
    print(f"│  Звука по факту  : {human(raw_audio)}")
    print(f"│  Считать придётся: {human(eff_audio)} "
          f"(Whisper округляет каждую запись до 30 с)")
    print(f"│  Прикидка времени: ~{human(estimate_seconds(plan, eff_audio, beam))} "
          f"(грубо, уточнится на первых файлах)")

    if plan.warnings:
        print("├─ Внимание")
        for w in plan.warnings:
            print(f"│  ! {w}")
    print("└─")


# ────────────────────────────────────────────────────────────────────────────
#  CLI
# ────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Транскрипция HTML-экспорта чата Telegram (openai-whisper).",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("chat_dir", nargs="?",
                    help="Папка с экспортом (там, где messages.html)")
    ap.add_argument("-o", "--output", default=None,
                    help="Имя выходного .txt (по умолчанию transcript.txt)")
    ap.add_argument("-u", "--user", action="append", default=[],
                    help="Имя автора, можно повторять. Совпадение по подстроке, "
                         "регистр не важен. Без флага — весь чат")
    ap.add_argument("--doctor", action="store_true",
                    help="Проверить окружение: видит ли torch видеокарту, "
                         "есть ли ffmpeg")
    ap.add_argument("--list-users", action="store_true",
                    help="Показать авторов чата и выйти")
    ap.add_argument("--plan", action="store_true",
                    help="Показать железо, план и прикидку времени, не считая")
    ap.add_argument("--dry-run", action="store_true",
                    help="Разобрать HTML и записать .txt без транскрипции")

    g = ap.add_argument_group("Вычисления")
    g.add_argument("--device", default="auto",
                   help="auto / cpu / cuda / mps (по умолчанию auto)")
    g.add_argument("--model", default="auto",
                   help="auto / tiny / base / small / medium / turbo / large-v3. "
                        "auto: на GPU turbo, на CPU small")
    g.add_argument("--jobs", default="auto",
                   help="Процессов Whisper параллельно (только для CPU)")
    g.add_argument("--threads", type=int, default=0,
                   help="Потоков torch на процесс (0 — авто)")
    g.add_argument("--batch", default="auto",
                   help="Записей в пакете на GPU: auto / число / off")
    g.add_argument("--io-threads", type=int, default=0,
                   help="Потоков на чтение и декодирование аудио (0 — авто)")
    g.add_argument("--download-root", default="",
                   help="Куда класть веса моделей (по умолчанию ~/.cache/whisper)")

    w = ap.add_argument_group("Качество распознавания")
    w.add_argument("--language", default="ru",
                   help="Код языка, напр. ru. auto — определять по звуку")
    w.add_argument("--beam-size", type=int, default=1,
                   help="1 — жадный поиск (по умолчанию, быстро). "
                        "5 — точнее, но в разы дольше")
    w.add_argument("--best-of", type=int, default=5,
                   help="Кандидатов при семплировании (когда beam-size = 1)")
    w.add_argument("--condition-on-previous", action="store_true",
                   help="Передавать модели предыдущий текст. По умолчанию "
                        "выключено: на коротких голосовых это главный источник "
                        "зацикливаний")
    w.add_argument("--initial-prompt", default="",
                   help="Подсказка модели: имена, термины, жаргон из чата")
    w.add_argument("--translate", action="store_true",
                   help="Переводить на английский вместо расшифровки")

    o = ap.add_argument_group("Вывод")
    o.add_argument("--skip-video", action="store_true",
                   help="Не трогать обычные видео из video_files/")
    o.add_argument("--no-dates", action="store_true",
                   help="Не вставлять разделители по датам")
    o.add_argument("--no-notes", action="store_true",
                   help="Не помечать фото/стикеры/файлы")
    o.add_argument("--keep-artifacts", action="store_true",
                   help="Не вычищать «Субтитры сделал…» и прочий мусор Whisper")
    o.add_argument("--no-cache", action="store_true",
                   help="Игнорировать кэш транскрипций")
    o.add_argument("--flush-every", type=int, default=50,
                   help="Обновлять .txt каждые N файлов, чтобы заглядывать "
                        "в него по ходу прогона. 0 — только в конце")
    o.add_argument("--limit", type=int, default=0,
                   help="Обработать не больше N файлов (для пробы)")
    return ap


# ────────────────────────────────────────────────────────────────────────────
#  main
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = build_parser().parse_args()

    if args.doctor:
        doctor()
        return
    if not args.chat_dir:
        sys.exit("Укажите папку с экспортом. Справка: --help, "
                 "проверка окружения: --doctor")

    chat_dir = Path(args.chat_dir).expanduser().resolve()
    if not chat_dir.is_dir():
        sys.exit(f"Папка не найдена: {chat_dir}")

    print(f"Разбираю экспорт: {chat_dir}")
    messages = collect_messages(chat_dir)
    print(f"Всего сообщений: {len(messages)}\n")

    if args.list_users:
        counts: dict[str, int] = {}
        for m in messages:
            counts[m.sender] = counts.get(m.sender, 0) + 1
        print("Авторы в чате:")
        for name, n in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {n:7d}  {name}")
        return

    if args.user:
        needles = [u.strip().lower() for u in args.user if u.strip()]
        selected = [m for m in messages
                    if any(n in m.sender.lower() for n in needles)]
        if not selected:
            print("По заданному имени ничего не найдено. Список: --list-users")
            return
        print(f"Фильтр по автору {args.user}: {len(selected)} сообщений")
        messages = selected

    # ── что считать ─────────────────────────────────────────────────────
    todo: list[tuple[Message, Path]] = []
    empty = 0
    stickers = 0
    for m in messages:
        if not m.media_path or m.media_missing:
            continue
        if args.skip_video and m.media_kind == "видео":
            continue
        full = chat_dir / m.media_path
        if not full.exists():
            m.media_missing = True
            continue
        low = full.name.lower()
        if low.endswith((".webp", ".tgs")) or (
                low.endswith(".webm") and low.startswith("sticker")):
            m.media_missing = True      # стикер: звуковой дорожки нет
            stickers += 1
            continue
        try:
            if full.stat().st_size < 512:
                m.media_missing = True
                empty += 1
                continue
        except OSError:
            m.media_missing = True
            continue
        todo.append((m, full))

    if empty:
        print(f"Пропущено пустых/битых файлов: {empty}")
    if stickers:
        print(f"Пропущено стикеров без звука: {stickers}")
    if args.limit:
        todo = todo[:args.limit]

    raw_audio = sum(dur_to_sec(m.media_dur) for m, _ in todo)
    eff_audio = sum(weight(dur_to_sec(m.media_dur)) for m, _ in todo)
    out_path = Path(args.output) if args.output else Path("transcript.txt")

    def flush(quiet: bool = False) -> None:
        text, dropped = render(messages, not args.no_dates,
                               not args.no_notes, args.keep_artifacts)
        # через временный файл: обрыв на середине не испортит уже готовый .txt
        tmp = out_path.with_suffix(out_path.suffix + ".part")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_path)
        if quiet:
            return
        if dropped:
            print(f"Вычищено пустышек Whisper: {dropped} "
                  f"(вернуть — флаг --keep-artifacts)")
        print(f"Готово: {out_path.resolve()}  ({len(text)} символов)")

    hw = probe_hardware()
    plan = build_plan(args, hw, len(todo))
    print_report(hw, plan, len(todo), eff_audio, raw_audio, args.beam_size)
    print()

    if args.plan:
        return
    if args.dry_run:
        print("--dry-run: транскрипция пропущена.\n")
        flush()
        return
    if not todo:
        print("Транскрибировать нечего.\n")
        flush()
        return

    # ── ключи по содержимому + подъём старого кэша ──────────────────────
    lang_key = args.language.lower()
    key2msgs: dict[str, list[Message]] = {}
    paths: dict[str, str] = {}
    weights: dict[str, float] = {}
    sizes: dict[str, tuple[str, int]] = {}

    print("Считаю подписи файлов…")
    for m, full in todo:
        try:
            sig = file_sig(full)
            size = full.stat().st_size
        except Exception as e:
            print(f"  ! {full.name}: {e}")
            continue
        key = Cache.key(plan.model, lang_key, sig)
        key2msgs.setdefault(key, []).append(m)
        paths[key] = str(full)
        weights[key] = weight(dur_to_sec(m.media_dur))
        sizes[key] = (m.media_path, size)

    dedup = len(todo) - len(key2msgs)
    if dedup > 0:
        print(f"  одинаковых файлов схлопнуто: {dedup}")

    cache = Cache(chat_dir / CACHE_NAME)
    pending: list[tuple[str, str]] = []
    hits = 0

    for key, path in paths.items():
        cached = None if args.no_cache else cache.get(key)
        if cached is None and not args.no_cache:
            rel, size = sizes[key]
            legacy = cache.get_legacy(plan.model, lang_key, rel, size)
            if legacy is not None:
                cache.adopt(key, legacy)
                cached = legacy
        if cached is not None:
            for m in key2msgs[key]:
                m.transcript = cached
            hits += 1
        else:
            pending.append((key, path))

    if hits:
        print(f"  из кэша: {hits}" +
              (f" (из них подняты из прошлых запусков: {cache.migrated})"
               if cache.migrated else ""))
    if not pending:
        cache.save()
        print("\nВсё уже посчитано раньше.\n")
        flush()
        return

    # длинные записи первыми: так воркеры не простаивают в конце
    pending.sort(key=lambda kp: -weights[kp[0]])
    todo_weight = sum(weights[k] for k, _ in pending)
    print(f"  осталось посчитать: {len(pending)} "
          f"(~{human(todo_weight)} машинного звука)\n")

    prog = Progress(todo_weight, len(pending))
    sink = Sink(cache, prog, key2msgs, weights, paths)
    sink.on_flush = flush
    sink.flush_every = max(0, args.flush_every)
    if sink.flush_every:
        flush(quiet=True)       # чтобы файл появился сразу, а не через полчаса
        print(f"  .txt обновляется каждые {sink.flush_every} файлов: "
              f"{out_path.resolve()}\n")
    cfg = make_worker_cfg(args, plan)

    try:
        if plan.device != "cpu":
            errors = run_gpu(pending, cfg, sink, plan.batch, plan.io_threads)
        elif plan.workers > 1 and len(pending) > 1:
            errors = run_parallel(pending, cfg, sink, plan.workers)
        else:
            errors = run_serial(pending, cfg, sink)
    except AbortRun as e:
        msg = str(e)
        print(f"\n! Остановлено: одна и та же ошибка повторилась "
              f"{Sink.STORM} раз подряд.")
        print(f"    {msg}")
        print("  Продолжать бессмысленно — вот что стоит попробовать:")
        if "scalar type" in msg or "dtype" in msg or "Half" in msg:
            print("    · --device cpu — обойти несовместимость типов в CUDA")
            print("    · переустановить torch под свою CUDA: --doctor")
        elif "out of memory" in msg.lower():
            print("    · --batch off, либо модель полегче (--model small)")
        elif "ffmpeg" in msg.lower() or "Failed to load audio" in msg:
            print("    · проверить ffmpeg: --doctor")
        else:
            print("    · --model small --batch off для проверки на минимуме")
        print("  Всё посчитанное до остановки сохранено.")
        errors = sink.errors
    except RuntimeError as e:
        print(f"\n! Не удалось запустить модель: {e}")
        errors = sink.errors
    except KeyboardInterrupt:
        print("\nПрервано — сохраняю то, что успели.")
        errors = sink.errors
    finally:
        cache.save()

    took = time.time() - prog.started
    speed = prog.done_weight / took if took > 0 else 0
    print(f"\nПосчитано файлов: {prog.done_files}, время: {human(took)}, "
          f"скорость: {speed:.2f}× реального времени")
    if sink.no_audio:
        print(f"Без звуковой дорожки (стикеры, немые видео): {sink.no_audio}")
    if errors:
        print(f"Ошибок: {errors}")
    flush()


if __name__ == "__main__":
    main()
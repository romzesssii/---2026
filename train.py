"""
Программа обучения модели YOLO для распознавания подозрительных предметов.

Выбираете папку с датасетом (формат YOLO), задаёте параметры и запускаете
обучение. Лучшие веса копируются в  models/best.pt  - их использует app.py.

Запуск:  python train.py
"""
import queue
import shutil
import threading
import time
from pathlib import Path
from tkinter import Tk, StringVar, filedialog, messagebox, END, DISABLED, NORMAL
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
MODELS_DIR = BASE_DIR / "models"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Возможные расположения подвыборок внутри папки датасета
SPLIT_VARIANTS = {
    "train": ["train/images", "images/train", "train"],
    "val": ["valid/images", "val/images", "images/val", "images/valid",
            "validation/images", "valid", "val"],
    "test": ["test/images", "images/test", "test"],
}


# --------------------------------------------------------------------------
# Подготовка датасета
# --------------------------------------------------------------------------
def _has_images(folder: Path) -> bool:
    return folder.is_dir() and any(
        f.suffix.lower() in IMG_EXT for f in folder.iterdir() if f.is_file())


def _find_split(root: Path, split: str):
    for rel in SPLIT_VARIANTS[split]:
        p = root / rel
        if _has_images(p):
            return p
    return None


def _labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return images_dir


def _read_names(root: Path, train_dir: Path):
    """Имена классов: из yaml -> classes.txt -> по разметке."""
    for y in sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml")):
        try:
            data = yaml.safe_load(y.read_text(encoding="utf-8"))
            names = data.get("names") if isinstance(data, dict) else None
            if isinstance(names, dict):
                return [names[k] for k in sorted(names, key=int)]
            if isinstance(names, list) and names:
                return names
        except Exception:
            continue
    txt = root / "classes.txt"
    if txt.exists():
        return [l.strip() for l in txt.read_text(encoding="utf-8").splitlines()
                if l.strip()]
    max_id = -1
    for i, f in enumerate(_labels_dir(train_dir).glob("*.txt")):
        if i > 2000:
            break
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.split():
                max_id = max(max_id, int(float(line.split()[0])))
    if max_id < 0:
        raise ValueError("Не удалось определить классы: нет data.yaml, "
                         "classes.txt и файлов разметки.")
    return [f"class_{i}" for i in range(max_id + 1)]


def prepare_dataset(root: Path, log) -> Path:
    """Возвращает путь к data.yaml, пригодному для обучения."""
    if root.is_file() and root.suffix in (".yaml", ".yml"):
        return root
    if not root.is_dir():
        raise ValueError(f"Папка не найдена: {root}")

    train = _find_split(root, "train")
    if train is None:
        raise ValueError(
            "Не найдена обучающая выборка. Ожидается структура:\n"
            "  train/images + train/labels, valid/images + valid/labels\n"
            "(или images/train, labels/train и т.д.)")
    val = _find_split(root, "val")
    if val is None:
        log("ВНИМАНИЕ: валидационная выборка не найдена, используется train.")
        val = train
    test = _find_split(root, "test")
    names = _read_names(root, train)

    cfg = {
        "path": root.resolve().as_posix(),
        "train": train.resolve().as_posix(),
        "val": val.resolve().as_posix(),
        "names": {i: n for i, n in enumerate(names)},
    }
    if test is not None:
        cfg["test"] = test.resolve().as_posix()

    target = root / "data_auto.yaml"
    try:
        target.write_text(yaml.safe_dump(cfg, allow_unicode=True),
                          encoding="utf-8")
    except OSError:
        RUNS_DIR.mkdir(exist_ok=True)
        target = RUNS_DIR / "data_auto.yaml"
        target.write_text(yaml.safe_dump(cfg, allow_unicode=True),
                          encoding="utf-8")
    log(f"Датасет: классов {len(names)} -> {', '.join(map(str, names))}")
    log(f"Конфигурация: {target}")
    return target


def fmt_time(sec: float) -> str:
    sec = max(int(sec), 0)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# --------------------------------------------------------------------------
# Окно обучения
# --------------------------------------------------------------------------
class TrainApp:
    def __init__(self, root: Tk):
        self.root = root
        root.title("Обучение модели - подозрительные предметы")
        root.geometry("900x600")
        self.q = queue.Queue()
        self.stop_flag = False
        self.training = False

        self.v_dataset = StringVar()
        self.v_base = StringVar(value="yolo11n.pt")
        self.v_epochs = StringVar(value="30")
        self.v_batch = StringVar(value="16")
        self.v_imgsz = StringVar(value="640")
        self.v_workers = StringVar(value="4")
        self.v_device = StringVar(value="cpu")

        row = ttk.Frame(root)
        row.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(row, text="Папка с данными:").pack(side="left")
        ttk.Entry(row, textvariable=self.v_dataset).pack(
            side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Выбрать...", command=self._pick).pack(side="left")

        params = ttk.Frame(root)
        params.pack(fill="x", padx=10, pady=4)
        for i, (label, var) in enumerate([
                ("Базовая модель", self.v_base), ("Эпохи", self.v_epochs),
                ("Batch", self.v_batch), ("imgsz", self.v_imgsz),
                ("Workers", self.v_workers),
                ("Устройство (cpu / 0)", self.v_device)]):
            ttk.Label(params, text=label).grid(row=0, column=i, padx=4)
            ttk.Entry(params, textvariable=var, width=14).grid(
                row=1, column=i, padx=4)

        btns = ttk.Frame(root)
        btns.pack(fill="x", padx=10, pady=8)
        self.btn_start = ttk.Button(btns, text="Начать обучение",
                                    command=self.start)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(btns, text="Остановить", command=self.stop,
                                   state=DISABLED)
        self.btn_stop.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(btns, length=300)
        self.progress.pack(side="left", padx=12)
        self.lbl_progress = ttk.Label(btns, text="")
        self.lbl_progress.pack(side="left")

        self.lbl_eta = ttk.Label(root, text="Время: -")
        self.lbl_eta.pack(anchor="w", padx=10)

        self.log_box = ScrolledText(root, state=DISABLED)
        self.log_box.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.root.after(30, self._poll)

    def _pick(self):
        d = filedialog.askdirectory(title="Папка с датасетом")
        if d:
            self.v_dataset.set(d)

    def log(self, text: str):
        self.q.put(("log", text))

    def start(self):
        if self.training:
            return
        try:
            cfg = dict(
                dataset=self.v_dataset.get().strip(),
                weights=self.v_base.get().strip() or "yolo11n.pt",
                epochs=int(self.v_epochs.get()),
                batch=int(self.v_batch.get()),
                imgsz=int(self.v_imgsz.get()),
                workers=int(self.v_workers.get()),
                device=self.v_device.get().strip() or "cpu",
            )
        except ValueError:
            messagebox.showerror("Ошибка", "Числовые параметры заданы неверно.")
            return
        if not cfg["dataset"]:
            messagebox.showwarning("Нет данных", "Выберите папку с данными.")
            return
        self.training = True
        self.stop_flag = False
        self.start_time = time.time()
        self.lbl_eta.configure(text="Время: идёт расчёт...")
        self.btn_start.configure(state=DISABLED)
        self.btn_stop.configure(state=NORMAL)
        self.progress.configure(maximum=cfg["epochs"], value=0)
        threading.Thread(target=self._worker, args=(cfg,), daemon=True).start()

    def stop(self):
        self.stop_flag = True
        self.log("Остановка обучения после текущего шага...")

    def _worker(self, cfg):
        try:
            data = prepare_dataset(Path(cfg["dataset"]), self.log)
            model = YOLO(cfg["weights"])
            total = cfg["epochs"]

            state = {"t0": time.time(), "batch": 0, "last": 0.0}

            def push_eta(trainer, done_epochs):
                frac = done_epochs / max(trainer.epochs, 1)
                if frac <= 0:
                    return
                elapsed = time.time() - state["t0"]
                self.q.put(("eta", elapsed, elapsed * (1 - frac) / frac))

            def on_epoch_start(trainer):
                state["batch"] = 0

            def on_batch_end(trainer):
                state["batch"] += 1
                now = time.time()
                if now - state["last"] >= 2:
                    state["last"] = now
                    nb = max(len(trainer.train_loader), 1)
                    push_eta(trainer, trainer.epoch + min(state["batch"] / nb, 1.0))
                if self.stop_flag:
                    trainer.stop = True

            def on_epoch_end(trainer):
                m = trainer.metrics or {}
                try:
                    losses = trainer.label_loss_items(trainer.tloss)
                    loss_txt = " ".join(
                        f"{k.split('/')[-1]}={v:.3f}" for k, v in losses.items())
                except Exception:
                    loss_txt = ""
                self.log(
                    f"Эпоха {trainer.epoch + 1}/{total}: {loss_txt} | "
                    f"P={m.get('metrics/precision(B)', 0):.3f} "
                    f"R={m.get('metrics/recall(B)', 0):.3f} "
                    f"mAP50={m.get('metrics/mAP50(B)', 0):.3f} "
                    f"mAP50-95={m.get('metrics/mAP50-95(B)', 0):.3f}")
                self.q.put(("progress", trainer.epoch + 1, total))
                push_eta(trainer, trainer.epoch + 1)
                if self.stop_flag:
                    trainer.stop = True

            def on_train_end(trainer):
                best = Path(str(trainer.best))
                if best.exists():
                    MODELS_DIR.mkdir(exist_ok=True)
                    dst = MODELS_DIR / "best.pt"
                    shutil.copy2(best, dst)
                    self.log(f"Лучшие веса скопированы: {dst}")

            model.add_callback("on_train_epoch_start", on_epoch_start)
            model.add_callback("on_train_batch_end", on_batch_end)
            model.add_callback("on_fit_epoch_end", on_epoch_end)
            model.add_callback("on_train_end", on_train_end)

            self.log("Старт обучения...")
            model.train(data=str(data), epochs=total, batch=cfg["batch"],
                        imgsz=cfg["imgsz"], workers=cfg["workers"],
                        device=cfg["device"], project=str(RUNS_DIR),
                        name="suspicious", plots=True)
            self.log(f"Готово. Графики и матрица ошибок: {RUNS_DIR}")
        except Exception as e:  # noqa: BLE001
            self.log(f"ОШИБКА: {e}")
        finally:
            self.q.put(("end",))

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "log":
                    self.log_box.configure(state=NORMAL)
                    self.log_box.insert(END, msg[1] + "\n")
                    self.log_box.see(END)
                    self.log_box.configure(state=DISABLED)
                elif msg[0] == "progress":
                    self.progress.configure(value=msg[1])
                    self.lbl_progress.configure(text=f"{msg[1]}/{msg[2]}")
                elif msg[0] == "eta":
                    finish = time.strftime("%H:%M", time.localtime(time.time() + msg[2]))
                    self.lbl_eta.configure(
                        text=f"Прошло: {fmt_time(msg[1])}  |  Осталось ≈ {fmt_time(msg[2])}  |  Окончание ≈ {finish}")
                elif msg[0] == "end":
                    self.training = False
                    self.lbl_eta.configure(
                        text=f"Завершено. Общее время: {fmt_time(time.time() - self.start_time)}")
                    self.btn_start.configure(state=NORMAL)
                    self.btn_stop.configure(state=DISABLED)
        except queue.Empty:
            pass
        self.root.after(30, self._poll)


if __name__ == "__main__":
    tk_root = Tk()
    TrainApp(tk_root)
    tk_root.mainloop()
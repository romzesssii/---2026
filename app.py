"""
Приложение: распознавание подозрительных предметов на фото и видео.

Использует веса, полученные программой обучения (train.py):
models/best.pt подставляется автоматически, если файл существует.
Подозрительные предметы подсвечиваются красным.

Запуск:  python app.py
"""
import queue
import threading
import time
from pathlib import Path
from tkinter import (Tk, StringVar, BooleanVar, Label, Canvas, filedialog,
                     messagebox)
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE_DIR / "models" / "best.pt"
OUT_DIR = BASE_DIR / "results"


class App:
    def __init__(self, root: Tk):
        self.root = root
        root.title("Suspicious Object Detector")
        root.geometry("1000x680")

        self.q = queue.Queue()
        self.model = None
        self.model_path = None
        self.running = False
        self.last_frame = None
        self.photo_ref = None

        self.v_weights = StringVar(
            value=str(DEFAULT_WEIGHTS) if DEFAULT_WEIGHTS.exists() else "")
        self.v_conf = StringVar(value="0.4")
        self.v_susp = StringVar()
        self.v_savevideo = BooleanVar(value=True)

        row = ttk.Frame(root)
        row.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(row, text="Веса модели (.pt):").pack(side="left")
        ttk.Entry(row, textvariable=self.v_weights).pack(
            side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Выбрать...", command=self._pick_weights).pack(
            side="left")

        row2 = ttk.Frame(root)
        row2.pack(fill="x", padx=10, pady=4)
        ttk.Label(row2, text="Порог уверенности:").pack(side="left")
        ttk.Entry(row2, textvariable=self.v_conf, width=6).pack(
            side="left", padx=6)
        ttk.Label(row2, text="Подозрительные классы (через запятую, "
                             "пусто = все):").pack(side="left", padx=(12, 0))
        ttk.Entry(row2, textvariable=self.v_susp, width=30).pack(
            side="left", padx=6)

        row3 = ttk.Frame(root)
        row3.pack(fill="x", padx=10, pady=4)
        ttk.Button(row3, text="Загрузить фото",
                   command=self.load_image).pack(side="left")
        ttk.Button(row3, text="Загрузить видео",
                   command=self.load_video).pack(side="left", padx=6)
        ttk.Button(row3, text="Стоп", command=self._stop_video).pack(
            side="left")
        ttk.Button(row3, text="Сохранить кадр",
                   command=self.save_frame).pack(side="left", padx=6)
        ttk.Checkbutton(row3, text="Сохранять обработанное видео",
                        variable=self.v_savevideo).pack(side="left", padx=12)

        self.lbl_stats = Label(root, text="Объектов: 0 | Подозрительных: 0",
                               font=("Arial", 11, "bold"))
        self.lbl_stats.pack(anchor="w", padx=10)
        self.canvas = Canvas(root, bg="#222", width=900, height=470)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=8)
        self.root.after(30, self._poll)

    # ---------------- модель и настройки ----------------
    def _pick_weights(self):
        p = filedialog.askopenfilename(title="Веса модели",
                                       filetypes=[("PyTorch", "*.pt")])
        if p:
            self.v_weights.set(p)

    def _get_model(self):
        path = self.v_weights.get().strip()
        if not path:
            raise ValueError("Укажите файл весов (.pt). Сначала обучите модель "
                             "программой train.py.")
        if self.model is None or self.model_path != path:
            self.model = YOLO(path)
            self.model_path = path
        return self.model

    def _settings(self):
        conf = float(self.v_conf.get().replace(",", "."))
        susp = {s.strip().lower() for s in self.v_susp.get().split(",")
                if s.strip()}
        return conf, susp

    @staticmethod
    def _detect(model, frame, conf, susp):
        res = model.predict(frame, conf=conf, verbose=False)[0]
        out = frame.copy()
        total = bad = 0
        for box in res.boxes:
            name = str(res.names[int(box.cls[0])])
            score = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            is_bad = (not susp) or name.lower() in susp
            color = (0, 0, 255) if is_bad else (0, 200, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, f"{name} {score:.2f}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            total += 1
            bad += int(is_bad)
        if bad:
            cv2.putText(out, f"ALERT: {bad}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        return out, (total, bad)

    # ---------------- фото ----------------
    def load_image(self):
        p = filedialog.askopenfilename(
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not p:
            return
        try:
            model = self._get_model()
            conf, susp = self._settings()
            frame = cv2.imdecode(np.fromfile(p, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            out, stats = self._detect(model, frame, conf, susp)
            self._show(out, stats)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Ошибка", str(e))

    # ---------------- видео ----------------
    def load_video(self):
        if self.running:
            return
        p = filedialog.askopenfilename(
            filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv")])
        if not p:
            return
        try:
            model = self._get_model()
            conf, susp = self._settings()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Ошибка", str(e))
            return
        self.running = True
        threading.Thread(target=self._video_worker,
                         args=(model, p, conf, susp), daemon=True).start()

    def _stop_video(self):
        self.running = False

    def _video_worker(self, model, path, conf, susp):
        cap = cv2.VideoCapture(path)
        writer = None
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    break
                out, stats = self._detect(model, frame, conf, susp)
                if self.v_savevideo.get():
                    if writer is None:
                        OUT_DIR.mkdir(exist_ok=True)
                        h, w = out.shape[:2]
                        dst = OUT_DIR / f"{Path(path).stem}_result.mp4"
                        writer = cv2.VideoWriter(
                            str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                            (w, h))
                    writer.write(out)
                while self.q.qsize() > 3 and self.running:
                    time.sleep(0.005)
                self.q.put(("frame", out, stats))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", str(e)))
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            self.running = False

    # ---------------- вывод ----------------
    def save_frame(self):
        if self.last_frame is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png",
                                         filetypes=[("PNG", "*.png")])
        if p:
            cv2.imencode(".png", self.last_frame)[1].tofile(p)

    def _show(self, bgr, stats):
        self.last_frame = bgr
        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)
        h, w = bgr.shape[:2]
        k = min(cw / w, ch / h)
        img = cv2.resize(bgr, (int(w * k), int(h * k)))
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.photo_ref = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo_ref)
        self.lbl_stats.configure(
            text=f"Объектов: {stats[0]} | Подозрительных: {stats[1]}")

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "frame":
                    self._show(msg[1], msg[2])
                elif msg[0] == "error":
                    messagebox.showerror("Ошибка", msg[1])
        except queue.Empty:
            pass
        self.root.after(30, self._poll)


if __name__ == "__main__":
    tk_root = Tk()
    App(tk_root)
    tk_root.mainloop()

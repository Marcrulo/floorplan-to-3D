"""floorplan2sh3d-gui: paste a listing link, get the home as a Sweet Home 3D file."""
from __future__ import annotations

import base64
import io
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import font, ttk
from typing import Callable

import pytesseract
from PIL import Image

from floorplan.listing import ListingError
from floorplan.listing.convert import ListingResult, convert_listing, describe

SH3D_FLATPAK = "com.sweethome3d.Sweethome3d"
THUMB_PX = 160
TESSERACT_HINT = "Install Tesseract with Danish support: sudo apt install tesseract-ocr tesseract-ocr-dan"


def _thumbnail(path: Path) -> tk.PhotoImage:
    """Tk's own PNG support, so no extra Pillow/Tk package is needed."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((THUMB_PX, THUMB_PX))
        buf = io.BytesIO()
        im.save(buf, "PNG")
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue()))


def open_in_sweet_home_3d(path: Path) -> None:
    """The Sweet Home 3D Flatpak if installed, else whatever the desktop opens .sh3d files with."""
    flatpak = shutil.which("flatpak")
    if flatpak and subprocess.run([flatpak, "info", SH3D_FLATPAK], capture_output=True).returncode == 0:
        subprocess.Popen([flatpak, "run", SH3D_FLATPAK, str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class App(tk.Tk):
    def __init__(self, convert: Callable[..., ListingResult] = convert_listing, out_root: Path = Path("plans/out")):
        super().__init__()
        self.convert, self.out_root = convert, Path(out_root)
        self.result: ListingResult | None = None
        self.events: queue.Queue = queue.Queue()
        self.thumbs: list[tk.PhotoImage] = []
        self.floor_captions: list[ttk.Label] = []
        self.title("Floor plan → Sweet Home 3D")
        self.minsize(640, 420)

        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)

        ttk.Label(root, text="Listing link:").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.link = ttk.Entry(root)
        self.link.grid(row=0, column=1, sticky="ew")
        self.link.bind("<Return>", lambda e: self._on_convert())
        self.convert_button = ttk.Button(root, text="Convert", command=self._on_convert)
        self.convert_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(root, text="EDC, home, Nybolig, danbolig, Estate, RealMæglerne, LokalBolig; other agents' sites are "
                             "tried too.", foreground="#666").grid(row=1, column=1, columnspan=2, sticky="w", pady=(2, 0))

        bold = font.nametofont("TkDefaultFont").copy()
        bold.configure(weight="bold", size=bold.cget("size") + 2)
        self.name_label = ttk.Label(root, text="", font=bold)
        self.name_label.grid(row=2, column=0, columnspan=3, sticky="w", pady=(12, 4))

        self.floors = ttk.Frame(root)
        self.floors.grid(row=3, column=0, columnspan=3, sticky="w")

        self.status = tk.Text(root, height=9, wrap="word", relief="flat", background=self.cget("background"))
        self.status.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=(8, 8))
        self.status.configure(state="disabled")
        root.rowconfigure(4, weight=1)

        buttons = ttk.Frame(root)
        buttons.grid(row=5, column=0, columnspan=3, sticky="e")
        self.open_button = ttk.Button(buttons, text="Open in Sweet Home 3D", state="disabled",
                                      command=lambda: self.result and open_in_sweet_home_3d(self.result.sh3d))
        self.open_button.pack(side="left", padx=(0, 8))
        self.folder_button = ttk.Button(buttons, text="Open folder", state="disabled",
                                        command=lambda: self.result and subprocess.Popen(["xdg-open", str(self.result.folder)]))
        self.folder_button.pack(side="left")
        self.link.focus_set()

    # --- status text -------------------------------------------------------------------------------------------
    def status_text(self) -> str:
        return self.status.get("1.0", "end").strip()

    def _say(self, line: str) -> None:
        self.status.configure(state="normal")
        self.status.insert("end", line + "\n")
        self.status.see("end")
        self.status.configure(state="disabled")

    # --- running a conversion ----------------------------------------------------------------------------------
    def _on_convert(self) -> None:
        url = self.link.get().strip()
        if url and str(self.convert_button["state"]) != "disabled":
            self.start(url)

    def start(self, url: str) -> None:
        self.result = None
        self.convert_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.folder_button.configure(state="disabled")
        self.name_label.configure(text="")
        for child in self.floors.winfo_children():
            child.destroy()
        self.thumbs, self.floor_captions = [], []
        self.status.configure(state="normal")
        self.status.delete("1.0", "end")
        self.status.configure(state="disabled")
        threading.Thread(target=self._work, args=(url,), daemon=True).start()
        self.after(100, self._poll)

    def _work(self, url: str) -> None:
        try:
            result = self.convert(url, self.out_root, progress=lambda m: self.events.put(("progress", m)))
            self.events.put(("done", result))
        except ListingError as e:
            self.events.put(("error", str(e)))
        except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError) as e:
            self.events.put(("error", f"Text recognition failed ({e}). {TESSERACT_HINT}"))
        except Exception as e:  # shown in the window rather than lost in a thread
            self.events.put(("error", f"Something went wrong: {e}"))

    def _poll(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self._say(value)
                elif kind == "error":
                    self._say(value)
                    self.convert_button.configure(state="normal")
                    return
                else:
                    self._show(value)
                    return
        except queue.Empty:
            self.after(100, self._poll)

    def _show(self, result: ListingResult) -> None:
        self.result = result
        self.name_label.configure(text=result.name)
        for col, floor in enumerate(result.floors):
            cell = ttk.Frame(self.floors, padding=(0, 0, 12, 0))
            cell.grid(row=0, column=col, sticky="n")
            if floor.image and floor.image.exists():
                thumb = _thumbnail(floor.image)
                self.thumbs.append(thumb)
                ttk.Label(cell, image=thumb).pack()
            text = f"✓ {floor.caption}" if floor.ok else f"✗ {floor.caption}: {floor.reason}"
            caption = ttk.Label(cell, text=text, wraplength=THUMB_PX)
            caption.pack()
            self.floor_captions.append(caption)
        self._say("")
        for line in describe(result):
            self._say(line)
        self.convert_button.configure(state="normal")
        self.folder_button.configure(state="normal")
        if result.sh3d:
            self.open_button.configure(state="normal")


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()

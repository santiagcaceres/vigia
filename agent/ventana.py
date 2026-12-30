"""Ventana de la PC central: lista de clientes y cámaras a la izquierda, mosaico en vivo a la derecha.

Es la vista "de escritorio" para la oficina. A la izquierda están todos los clientes con sus
cámaras y el estado de cada una; se marcan las que se quieren mirar (una, varias, un cliente
entero) y el mosaico de la derecha muestra solo esas, a la velocidad del stream, con las personas
recuadradas, su número, los segundos en escena y la zona. La selección se guarda en disco.

Las cámaras en modo alarmas aparecen como "Escuchando alarmas" y solo muestran video mientras
alguien las mira desde el panel web.

Es también la "cara" del programa en Windows (el .exe no abre consola): pantalla de inicio de
sesión con usuario y clave de administrador, cabecera con el estado, y abajo el registro de lo que
va pasando. Cerrar la ventana cierra el programa (pide confirmación).

Se activa con `--ventana` (en el .exe viene activada; `--sin-ventana` la apaga, por ejemplo en un
servidor sin pantalla). Usa Tkinter (viene con Python) y muestra las imágenes como PPM, así no hace
falta Pillow.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import socket
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import arranque, estilo, marca

log = logging.getLogger("vigia.ventana")

TITULO = marca.NOMBRE
# «En vivo» sin nada elegido: qué hacer, con letra de la ventana (antes iba dibujado en la imagen, sin tildes)
EMPTY_TEXT = ("Elegí a la izquierda las cámaras que querés ver\n\n"
              "Un clic abre la cámara acá (Ctrl o Mayús para ver varias a la vez).\n"
              "Con «Ver con la IA de esta PC» se ven las personas, las zonas y los gestos, como los ve el análisis.\n\n"
              "Mirar una cámara no la pone a analizar: para que dé alertas y métricas,\n"
              "pestaña «Clientes» → «▶ Empezar a analizar».")
TILE_W, TILE_H = 640, 360
DRAW_FPS = 12.0  # el mosaico se dibuja como mucho tantas veces por segundo (el video se muestra a 10)
ESTADOS = {"en_linea": "En línea", "sin_conexion": "Sin conexión", "reconectando": "Reconectando",
           "error": "Error", "iniciando": "Conectando", "detenida": "Detenida", "escuchando": "Escuchando alarmas"}


def tile(frame: np.ndarray | None, name: str, state: str, tw: int = TILE_W, th: int = TILE_H) -> np.ndarray:
    """Una celda del mosaico de `tw`x`th`: el cuadro (o un fondo oscuro con el estado) y el nombre arriba."""
    k = max(1.0, th / TILE_H)  # letras y franja más grandes en celdas grandes
    if frame is None:
        img = np.full((th, tw, 3), (30, 30, 30), np.uint8)
        # el motivo entero, en varios renglones (antes un «Sin conexión: no se encuentra…» largo quedaba cortado,
        # y es justo lo que hay que leer)
        size = 0.7 * k if len(state) <= 40 else 0.55 * k
        lines = textwrap.wrap(state, max(12, int((tw - 32 * k) / (20 * size)))) or [""]
        step = int(34 * size)
        y = th // 2 - step * (len(lines) - 1) // 2
        for i, line in enumerate(lines[:6]):
            cv2.putText(img, line, (int(16 * k), y + i * step), cv2.FONT_HERSHEY_SIMPLEX, size, (170, 170, 170),
                        max(1, int(k)), cv2.LINE_AA)
    else:
        h, w = frame.shape[:2]
        scale = min(tw / w, th / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        img = np.zeros((th, tw, 3), np.uint8)
        y, x = (th - nh) // 2, (tw - nw) // 2
        img[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh),
                                             interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
    bar = int(22 * k)
    cv2.rectangle(img, (0, 0), (tw, bar), (0, 0, 0), -1)
    cv2.putText(img, name, (int(8 * k), int(16 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, (255, 255, 255),
                max(1, int(k)), cv2.LINE_AA)
    return img


def mosaic(tiles: list[tuple[str, np.ndarray | None, str]], size: tuple[int, int] | None = None) -> np.ndarray:
    """Arma la grilla: 1 cámara = 1 celda grande; 2 = lado a lado; 3-4 = 2x2; 5-9 = 3x3...
    Con `size` (ancho, alto del lugar en la ventana) las celdas lo llenan: antes medían siempre 640x360 y una sola
    cámara se veía chica en el medio de la pantalla (6 nov, pedido del dueño)."""
    n = max(1, len(tiles))
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    tw, th = TILE_W, TILE_H
    if size and size[0] >= cols * 160 and size[1] >= rows * 90:
        tw, th = size[0] // cols, size[1] // rows
    if not tiles:
        return tile(None, "Analitica Critica", "Elegi a la izquierda las camaras para ver", tw, th)
    grid = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, (name, frame, state) in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile(frame, name, state, tw, th)
    return grid


def tab_visible(root, notebook, tab) -> bool:
    """¿Se está viendo esa pestaña? (elegida y con la ventana sin minimizar)"""
    try:
        return notebook.select() == str(tab) and root.state() not in ("iconic", "withdrawn")
    except Exception:  # noqa: BLE001 - la ventana se está cerrando
        return False


def fit(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0) if max_w > 0 and max_h > 0 else 1.0
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


class LogHandler(logging.Handler):
    """Manda los mensajes del registro a la ventana (se muestran abajo, en lugar de la consola)."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.q: queue.Queue[str] = queue.Queue(maxsize=2000)
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "httpx":
            return  # los pedidos HTTP de rutina no le sirven al usuario
        try:
            self.q.put_nowait(self.format(record))
        except queue.Full:
            pass


def default_pc_name() -> str:
    try:
        return socket.gethostname() or "PC central"
    except OSError:
        return "PC central"


class Ventana:
    """Ventana Tkinter. `login` pide usuario y clave; `refresh` dibuja el mosaico; `pump` procesa
    los eventos. `selected_ids` dice qué cámaras hay que dibujar."""

    def __init__(self, state_file: Path | None = None):
        self.state_file = state_file
        self.failed = False
        self.open = False
        self.main_built = False
        self.on_logout: Callable[[], None] | None = None
        self.hooks: list[Callable[[], None]] = []  # se llaman en cada pump (resultados de red de la oficina)
        self.on_zones: Callable[[int], None] | None = None  # «✎ Marcar zonas» de «En vivo» (lo pone la Oficina)
        self._empty = False  # «En vivo» está mostrando el texto de «nada elegido»
        self._shown = False  # ya se dibujó una vez (se cierra la pantalla de carga del .exe)
        self.analyze = False
        self.seller = False  # vendedor: lo pone build_main
        self.on_demand = False  # app de escritorio: lo elegido se abre en esta PC (ver Agent._demand_tick)
        self.selected_at = 0.0  # cuándo cambió la selección (para no avisar en cada clic con Shift)
        self._selected: set[int] | None = self._load_selection()  # None = todavía no hay cámaras
        self._ai = self._load_ai()  # «Ver con la IA de esta PC» (casilla de «En vivo»)
        self._ai_var = None
        self._tree_ids: dict[str, int] = {}  # id del árbol -> id de cámara
        self._cam_rows: dict[int, str] = {}
        self._client_rows: dict[str, str] = {}
        self._known: list[tuple[int, str, str, str]] = []
        self._photo = None
        self._drawn: tuple | None = None  # lo que está dibujado en el mosaico (para no redibujar lo mismo)
        self._drawn_at = 0.0
        self.root = None
        self.log_handler = LogHandler()
        self._init_tk()

    # ---------------- Tkinter ----------------
    def _init_tk(self) -> None:
        try:
            import tkinter as tk
            from tkinter import messagebox, ttk
        except Exception as exc:  # Python sin Tk
            self.failed = True
            log.warning("No se puede abrir la ventana (%s). El agente sigue sin ella.", exc)
            return
        marca.set_app_id()
        try:
            self.root = tk.Tk()
        except Exception as exc:  # sin pantalla (servidor)
            self.failed = True
            log.warning("No se puede abrir la ventana (%s). El agente sigue sin ella.", str(exc).splitlines()[0])
            return
        self.tk, self.ttk, self.messagebox = tk, ttk, messagebox
        self.root.title(TITULO)
        marca.apply_icon(self.root)
        self.root.geometry("1280x760")
        self.root.minsize(900, 560)
        try:  # que ocupe toda la pantalla (en 1366x768 no sobra nada)
            if sys.platform in ("win32", "darwin"):
                self.root.state("zoomed")
            else:
                self.root.attributes("-zoomed", True)
        except Exception:  # noqa: BLE001
            pass
        self.root.protocol("WM_DELETE_WINDOW", self._ask_close)
        estilo.aplicar(self.root)
        self.open = True
        logging.getLogger().addHandler(self.log_handler)

    def _ask_close(self) -> None:
        if not self.main_built or not getattr(self, "analyze", False) or self.messagebox.askyesno(
                TITULO, f"¿Cerrar {marca.NOMBRE}?\n\nMientras esté cerrado, esta PC deja de analizar las cámaras."):
            self.close()

    # ---------------- inicio de sesión ----------------
    def login(self, do_login: Callable[[str, str, str, bool], object], pc_name: str | None = None,
              error: str | None = None, analyze: bool = True) -> object | None:
        """Pantalla de inicio de sesión. `do_login(usuario, clave, nombre_pc, analiza)` devuelve algo
        verdadero o lanza ValueError con el mensaje a mostrar. Devuelve ese resultado, o None si cerraron."""
        if not self.open:
            return None
        arranque.cerrar()  # la pantalla de carga queda siempre encima: taparía la entrada
        tk, ttk = self.tk, self.ttk
        frame = ttk.Frame(self.root, padding=30)
        frame.place(relx=0.5, rely=0.45, anchor="center")
        self._login_logo = marca.logo(self.root, 96)
        head = ttk.Frame(frame)
        head.grid(row=0, column=0, columnspan=2, pady=(0, 2))
        if self._login_logo is not None:
            ttk.Label(head, image=self._login_logo).pack(pady=(0, 6))
        ttk.Label(head, text=marca.NOMBRE, font=(estilo.familia(self.root), 24, "bold"), foreground=estilo.MARCA).pack()
        ttk.Label(frame, text="Gestión de clientes, cámaras y alertas", style="Suave.TLabel").grid(
            row=1, column=0, columnspan=2, pady=(0, 18))
        user, pwd = tk.StringVar(), tk.StringVar()
        for i, (label, var, show) in enumerate((("Usuario", user, ""), ("Clave", pwd, "•")), start=2):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", pady=5, padx=(0, 12))
            e = ttk.Entry(frame, textvariable=var, show=show, width=32)
            e.grid(row=i, column=1, pady=5)
            if i == 2:
                e.focus_set()
        msg = ttk.Label(frame, text=error or "Entrá con el usuario y la clave que te dio el administrador.",
                        foreground="#c0392b" if error else "#666", wraplength=380, justify="left")
        msg.grid(row=6, column=0, columnspan=2, pady=(10, 6), sticky="w")
        result: dict[str, object] = {"res": None}
        done = tk.BooleanVar(value=False)

        def submit(_e=None) -> None:
            if not user.get().strip() or not pwd.get():
                msg.configure(text="Completá usuario y clave.", foreground="#c0392b")
                return
            msg.configure(text="Conectando…", foreground="#666")
            self.root.update()
            try:
                result["res"] = do_login(user.get().strip(), pwd.get())
                done.set(True)
            except ValueError as exc:
                msg.configure(text=str(exc), foreground="#c0392b")

        ttk.Button(frame, text="Entrar", command=submit, style="Primario.TButton").grid(
            row=7, column=0, columnspan=2, pady=(8, 0), sticky="ew")
        self.root.bind("<Return>", submit)
        self.root.protocol("WM_DELETE_WINDOW", lambda: (self.close(), done.set(True)))
        try:
            self.root.wait_variable(done)
        except Exception:
            pass
        if self.open:
            self.root.unbind("<Return>")
            self.root.protocol("WM_DELETE_WINDOW", self._ask_close)
            frame.destroy()
        return result["res"]

    # ---------------- pantalla principal ----------------
    def build_main(self, title: str, analyze: bool = True, on_demand: bool = False, seller: bool = False) -> None:
        """Cabecera + pestañas. Con `analyze`, la primera pestaña es «En vivo» (mosaico de la IA). Con
        `on_demand`, la lista trae todas las cámaras y la que se elige se abre (se ve y se analiza) en esta PC."""
        if not self.open or self.main_built:
            return
        tk, ttk = self.tk, self.ttk
        self.analyze = analyze
        self.on_demand = on_demand
        self.seller = seller  # vendedor (2 dic): solo mira (sin «✎ Marcar zonas» ni la pestaña «Clientes»)
        # cabecera blanca: logo, nombre, estado y, a la derecha, el menú del usuario (la Oficina le suma «Buscar
        # actualización» y, si hay versión nueva, el botón para actualizar)
        top = ttk.Frame(self.root, padding=(14, 8), style="Cabecera.TFrame")
        top.pack(side="top", fill="x")
        tk.Frame(self.root, height=1, bg=estilo.BORDE).pack(side="top", fill="x")
        self.header = top
        self._header_logo = marca.logo(self.root, 28)
        if self._header_logo is not None:
            ttk.Label(top, image=self._header_logo, style="Cabecera.TLabel").pack(side="left", padx=(0, 8))
        ttk.Label(top, text=marca.NOMBRE, style="CabeceraMarca.TLabel").pack(side="left")
        self.status = ttk.Label(top, text="", style="CabeceraSuave.TLabel")
        self.status.pack(side="left", padx=(12, 0))
        user = ttk.Menubutton(top, text=title, style="Cabecera.TMenubutton")
        self.user_menu = tk.Menu(user, tearoff=False)
        self.user_menu.add_command(label="Cerrar sesión", command=self._logout)
        user["menu"] = self.user_menu
        user.pack(side="right")

        # abajo: la última línea del registro; «Registro» lo despliega entero
        bottom = ttk.Frame(self.root, style="Barra.TFrame", padding=(10, 3))
        bottom.pack(side="bottom", fill="x")
        self.last_line = ttk.Label(bottom, text="", style="Barra.TLabel")
        self.last_line.pack(side="left", fill="x", expand=True)
        self.log_btn = ttk.Button(bottom, text="Registro ▴", style="Barra.TButton", command=self._toggle_log)
        self.log_btn.pack(side="right")
        self.logbox = tk.Text(self.root, height=7, bg="#1b1f24", fg="#d0d6de", font=("Consolas", 9), relief="flat",
                              state="disabled", wrap="none", padx=8, pady=4)
        self.log_open = False

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side="top", fill="both", expand=True, padx=8, pady=(6, 6))
        if analyze:
            body = ttk.Frame(self.notebook)
            self.notebook.add(body, text="  En vivo  ")
            left = ttk.Frame(body, padding=10)
            left.pack(side="left", fill="y")
            ttk.Label(left, text="Cámaras" if on_demand else "Clientes y cámaras", style="Subtitulo.TLabel").pack(
                anchor="w")
            help_text = ("Clic en una cámara para verla (Ctrl o Mayús\npara varias)."
                         if on_demand else "Elegí qué ver (Ctrl o Shift para varias).\nUn cliente = todas sus cámaras.")
            ttk.Label(left, text=help_text, style="Suave.TLabel").pack(anchor="w", pady=(0, 6))
            # abajo y fijos (antes que la lista, que ocupa lo que sobra): en pantallas de 768 de alto no quedan tapados
            foot = ttk.Frame(left)
            foot.pack(side="bottom", fill="x")
            btns = ttk.Frame(foot)
            btns.pack(fill="x", pady=6)
            if not on_demand:  # a demanda no: abriría todas las cámaras de golpe
                ttk.Button(btns, text="Todas", command=self._select_all).pack(side="left", padx=(0, 4))
            if on_demand and not seller:  # las zonas de la cámara que se está mirando, sin ir a «Clientes»
                ttk.Button(btns, text="✎ Marcar zonas", command=self._zones).pack(side="left", padx=(0, 4))
            ttk.Button(btns, text="Cerrar todas" if on_demand else "Ninguna",
                       command=self._select_none).pack(side="left")
            if on_demand:  # mirar con la IA de esta PC: lo mismo que el análisis, sin guardar ni medir nada
                self._ai_var = tk.BooleanVar(value=self._ai)
                ttk.Checkbutton(foot, text="Ver con la IA de esta PC", variable=self._ai_var,
                                command=self._on_ai).pack(anchor="w", pady=(2, 0))
                ttk.Label(foot, text="Muestra personas, zonas y gestos como los ve\nel análisis. Solo para mirar: "
                                     "no guarda ni\nmide nada.", style="Suave.TLabel").pack(anchor="w")
            self.info = ttk.Label(foot, text="", style="Suave.TLabel", wraplength=340, justify="left")
            self.info.pack(anchor="w", pady=(4, 0))
            self.tree = ttk.Treeview(left, columns=("estado",), show="tree headings", selectmode="extended", height=10)
            self.tree.heading("#0", text="Cámara", anchor="w")
            self.tree.heading("estado", text="Estado", anchor="w")
            self.tree.column("#0", width=210)
            self.tree.column("estado", width=150)
            self.tree.pack(fill="both", expand=True)
            self.tree.bind("<<TreeviewSelect>>", self._on_select)
            right = tk.Frame(body, bg="#111")
            right.pack(side="right", fill="both", expand=True)
            self.canvas = tk.Label(right, bg="#111", fg="#c8ced8", justify="center",
                                   font=(estilo.familia(self.root), 12))
            self.canvas.pack(fill="both", expand=True)
            self.live_tab = body
        self.main_built = True

    def set_status(self, text: str, ok: bool = True) -> None:
        if self.main_built and self.open:
            self.status.configure(text=("● " if ok else "⚠ ") + text, foreground=estilo.OK if ok else estilo.ERROR)

    def _toggle_log(self) -> None:
        """Muestra u oculta el registro completo (abajo)."""
        self.log_open = not self.log_open
        if self.log_open:
            self.logbox.pack(side="bottom", fill="x", before=self.notebook)
            self.logbox.see("end")
        else:
            self.logbox.pack_forget()
        self.log_btn.configure(text="Registro ▾" if self.log_open else "Registro ▴")

    def _logout(self) -> None:
        extra = "\nLas cámaras dejan de analizarse hasta que vuelvas a entrar." if getattr(self, "analyze", False) else ""
        if self.messagebox.askyesno(TITULO, "¿Cerrar sesión y entrar con otro usuario?" + extra):
            if self.on_logout:
                self.on_logout()

    def _drain_log(self) -> None:
        if not self.main_built:
            return
        lines = []
        while True:
            try:
                lines.append(self.log_handler.q.get_nowait())
            except queue.Empty:
                break
        if not lines:
            return
        self.logbox.configure(state="normal")
        self.logbox.insert("end", "\n".join(lines) + "\n")
        n = int(self.logbox.index("end-1c").split(".")[0])
        if n > 300:
            self.logbox.delete("1.0", f"{n - 300}.0")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")
        last = lines[-1].strip().splitlines()[0] if lines[-1].strip() else ""
        self.last_line.configure(text=last[:160])

    def ai_view(self) -> bool:
        """¿Las cámaras que se miran se abren con la IA de esta PC? (sin ventana o sin la casilla: no)"""
        return bool(self._ai) and self._ai_var is not None

    def _on_ai(self) -> None:
        self._ai = bool(self._ai_var.get())
        self._save_selection()

    def _load_ai(self) -> bool:
        try:
            if self.state_file and self.state_file.exists():
                return bool(json.loads(self.state_file.read_text(encoding="utf-8")).get("ia", True))
        except Exception:
            pass
        return True  # pedido del dueño: por defecto se ve con la IA

    def _load_selection(self) -> set[int] | None:
        try:
            if self.state_file and self.state_file.exists():
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                return {int(x) for x in data.get("camaras", [])}
        except Exception:
            pass
        return None

    def _save_selection(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps({"camaras": sorted(self._selected or ()), "ia": bool(self._ai)}),
                                       encoding="utf-8")
        except Exception as exc:
            log.debug("No se pudo guardar la selección de la ventana: %s", exc)

    # ---------------- selección ----------------
    def selected_ids(self) -> set[int]:
        return set(self._selected or ())

    def _on_select(self, _event=None) -> None:
        chosen: set[int] = set()
        for item in self.tree.selection():
            if item in self._tree_ids:
                chosen.add(self._tree_ids[item])
            elif not self.on_demand:  # un cliente: todas sus cámaras (a demanda no: se abrirían todas)
                chosen.update(self._tree_ids[c] for c in self.tree.get_children(item) if c in self._tree_ids)
        self._selected = chosen
        self.selected_at = time.monotonic()
        self._save_selection()

    def _select_all(self) -> None:
        self.tree.selection_set(list(self._cam_rows.values()))

    def _zones(self) -> None:
        """«✎ Marcar zonas» de «En vivo»: el editor de zonas de la cámara elegida (una sola)."""
        ids = sorted(self._selected or ())
        if len(ids) != 1:
            return self.messagebox.showinfo(TITULO, "Elegí una sola cámara de la lista para marcarle las zonas.")
        if self.on_zones is not None:
            self.on_zones(ids[0])

    def show_camera(self, cam_id: int) -> bool:
        """Pasa a «En vivo» con esa cámara elegida (la pide «Clientes» → «Ver en la pestaña «En vivo»»). False si la
        cámara todavía no está en la lista."""
        row = self._cam_rows.get(cam_id)
        if not self.main_built or not self.analyze or row is None:
            return False
        self.notebook.select(self.live_tab)
        self.tree.selection_set(row)
        self.tree.see(row)
        self._on_select()
        return True

    def _select_none(self) -> None:
        self.tree.selection_set(())
        self._selected = set()
        self.selected_at = time.monotonic()
        self._save_selection()

    def set_cameras(self, cams: list[tuple[int, str, str, str]]) -> None:
        """cams: (id, cliente, nombre, estado). Rearma el árbol si cambió la lista; actualiza estados."""
        if not self.open or not self.main_built or not self.analyze:
            return
        if self._known and cams == self._known:
            return  # nada cambió (se llama en cada vuelta de la ventana, con todas las cámaras de todos los clientes)
        key = [(c[0], c[1], c[2]) for c in cams]
        if key != [(c[0], c[1], c[2]) for c in self._known]:
            self.tree.delete(*self.tree.get_children())
            self._tree_ids, self._cam_rows, self._client_rows = {}, {}, {}
            for cid, client, name, state in cams:
                if client not in self._client_rows:
                    self._client_rows[client] = self.tree.insert("", "end", text=client or "Sin cliente", open=True)
                row = self.tree.insert(self._client_rows[client], "end", text=name, values=(state,))
                self._tree_ids[row] = cid
                self._cam_rows[cid] = row
            if self._selected is None and self.on_demand:  # primera vez a demanda: nada abierto
                self._selected = set()
            elif self._selected is None:  # primera vez: todas (si son pocas) o el primer cliente
                ids = [c[0] for c in cams]
                first = cams[0][1] if cams else None
                self._selected = set(ids) if len(ids) <= 4 else {c[0] for c in cams if c[1] == first}
            rows = [self._cam_rows[cid] for cid in self._selected if cid in self._cam_rows]
            self.tree.selection_set(rows)
        else:
            for cid, _client, _name, state in cams:
                row = self._cam_rows.get(cid)
                if row is not None and self.tree.set(row, "estado") != state:
                    self.tree.set(row, "estado", state)
        self._known = cams

    def live_visible(self) -> bool:
        """¿Se está viendo «En vivo»? (esa pestaña elegida y la ventana sin minimizar). Si no, la app no analiza las
        cámaras abiertas y al rato les cierra el video: antes seguían gastando PC detrás de las otras pestañas."""
        if not self.open or not self.main_built or not self.analyze:
            return False
        return tab_visible(self.root, self.notebook, self.live_tab)

    # ---------------- dibujo ----------------
    def refresh(self, tiles: list[tuple[str, np.ndarray | None, str]], note: str = "") -> None:
        if not self.open or not self.main_built or not self.analyze:
            return
        if self.notebook.select() != str(self.live_tab):
            return  # no se dibuja el mosaico si no se está mirando esa pestaña
        try:
            if not tiles and self.on_demand:  # nada elegido: qué hacer, en palabras (una sola vez, no en cada cuadro)
                if not self._empty:
                    self._empty, self._photo, self._drawn = True, None, None
                    # (el vendedor no tiene «Clientes»: sin la última línea)
                    self.canvas.configure(image="", text=EMPTY_TEXT.rsplit("\n\n", 1)[0] if self.seller else EMPTY_TEXT)
                if note:
                    self.info.configure(text=note)
                return
            if self._empty:
                self._empty = False
                self.canvas.configure(text="")
            w, h = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
            if not self._new_drawing(tiles, (w, h)):
                if note:
                    self.info.configure(text=note)
                return
            img = mosaic(tiles, (w - 4, h - 4) if w > 1 and h > 1 else None)  # (el borde del lugar)
            if w > 1 and h > 1:
                img = fit(img, w, h)
            ok, ppm = cv2.imencode(".ppm", img)
            if ok:
                self._photo = self.tk.PhotoImage(data=ppm.tobytes())
                self.canvas.configure(image=self._photo)
            if note:
                self.info.configure(text=note)
        except Exception as exc:
            if self.open:
                log.debug("Ventana: no se pudo dibujar (%s)", exc)

    def _new_drawing(self, tiles: list, size: tuple[int, int]) -> bool:
        """¿Hay algo nuevo para dibujar? El ciclo de la ventana pasa unas 20 veces por segundo y armar el mosaico es lo
        más caro que hace: se rehace solo si llegó un cuadro, cambió el estado de una celda o el tamaño, y como mucho
        `DRAW_FPS` veces por segundo."""
        now = time.monotonic()
        if self._drawn is not None:
            if now - self._drawn_at < 1.0 / DRAW_FPS:
                return False
            old_size, old = self._drawn
            if old_size == size and len(old) == len(tiles) and all(
                    a[0] == b[0] and a[1] is b[1] and (a[1] is not None or a[2] == b[2]) for a, b in zip(old, tiles)):
                return False
        self._drawn, self._drawn_at = (size, list(tiles)), now
        return True

    def pump(self, ms: int = 40) -> bool:
        """Procesa los eventos de la ventana durante `ms` milisegundos. False si se cerró."""
        if not self.open:
            return False
        try:
            self._drain_log()
            for hook in self.hooks:
                hook()
            self.root.update_idletasks()
            self.root.update()
            if not self._shown:  # la ventana ya se dibujó: afuera la pantalla de carga
                self._shown = True
                arranque.cerrar()
            self.root.after(ms)  # sin callback: espera `ms` (como un sleep que no congela la ventana)
            return self.open
        except Exception:
            self.open = False
            return False

    def close(self) -> None:
        logging.getLogger().removeHandler(self.log_handler)
        if self.open and self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
        self.open = False

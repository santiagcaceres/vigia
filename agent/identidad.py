"""Pestaña «Identidad reservada» de la app de escritorio (12 dic, pedido del dueño: «un apartado "filtro de cara": que
nos llegue el video y censurar las caras de las personas, como borroso… en vivo, en otra sección, que se llamará
Identidad reservada, en tiempo real al video que nos llega por RTSP»).

Como «En vivo»: a la izquierda todas las cámaras de todos los clientes; las que se eligen se abren EN ESTA PC (el video
del grabador por RTSP, o el de Hik-Connect) y a la derecha se ven en mosaico, con las caras tapadas por la IA de la app
(`agent.vista.PrivateViewWorker`, `core/caras.py`). Lo que aparece en esta pestaña nunca tiene una cara sin tapar:
mientras la IA carga, o si falla, la celda muestra solo el motivo. No guarda ni manda nada (no es una cámara analizada:
no da alertas ni métricas) y es otra transmisión del grabador, aparte de la de la máquina que la analiza.

Para no gastar: con la pestaña oculta no se analiza nada (el video sigue abierto) y, si pasa más de `HIDE_STOP_S`
oculta, se cierra el video; al volver se abre de nuevo solo.
"""

from __future__ import annotations

import logging
import time

import cv2

from . import estilo
from .ventana import fit, mosaic
from .vista import PrivateViewWorker

log = logging.getLogger("vigia.identidad")

TAB_TEXT = "  Identidad reservada  "
DRAW_MS = 100  # el mosaico se redibuja 10 veces por segundo (con la pestaña a la vista)
LIST_EVERY_S = 1.0  # la lista y los estados, una vez por segundo
HIDE_STOP_S = 60.0  # oculta más que esto: se cierra el video (al volver se abre solo)
RETRY_S = 5.0  # si no se pudo pedir cómo conectarse, se reintenta
EMPTY_TEXT = ("Elegí a la izquierda las cámaras que querés ver con las caras tapadas\n\n"
              "Un clic abre la cámara acá (Ctrl o Mayús para ver varias a la vez).\n"
              "Las caras se tapan en esta PC antes de mostrar cada imagen: la imagen sin tapar\n"
              "nunca aparece en pantalla. No se guarda ni se manda nada.")
HELP_TEXT = ("Las caras se tapan en esta PC antes de mostrarse. Si la IA no ve a una persona (muy chica, casi toda "
             "tapada o a contraluz), su cara puede quedar a la vista: no es una garantía.")


class IdentidadReservada:
    """La pestaña. `app` es la Oficina (ventana, hilos en segundo plano y el analizador de esta PC: `agent_of`)."""

    def __init__(self, app, tab):
        self.app = app
        self.tab = tab
        self.tk, self.ttk = app.tk, app.ttk
        self.root = app.v.root
        self.notebook = getattr(app, "notebook", None)
        self.workers: dict[int, PrivateViewWorker] = {}
        self.chosen: set[int] = set()
        self._pending: set[int] = set()  # pedidos de conexión en camino
        self._gone: set[int] = set()  # el servidor no dio cómo conectarse (borrada, sin permiso)
        self._retry_at = 0.0
        self._hidden_since: float | None = None
        self._list_at = -1e9
        self._known: list[tuple[int, str, str]] = []
        self._tree_ids: dict[str, int] = {}
        self._cam_rows: dict[int, str] = {}
        self._empty = False
        self._photo = None
        self._build()
        # al cerrar la app: cerrar los videos y esperar un momento a que la IA termine el cuadro que está tapando (si el
        # programa sale con un hilo adentro del modelo, la librería del modelo lo corta de golpe)
        self.tab.bind("<Destroy>", lambda e: self.stop(wait=2.0) if e.widget is self.tab else None)
        self.root.after(DRAW_MS, self._tick)

    # ---------------- armado ----------------
    def _build(self) -> None:
        tk, ttk = self.tk, self.ttk
        left = ttk.Frame(self.tab, padding=10)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Cámaras", style="Subtitulo.TLabel").pack(anchor="w")
        ttk.Label(left, text="Clic en una cámara para verla con las caras\ntapadas (Ctrl o Mayús para varias).",
                  style="Suave.TLabel").pack(anchor="w", pady=(0, 6))
        foot = ttk.Frame(left)  # abajo y fijo (antes que la lista): en pantallas de 768 de alto no queda tapado
        foot.pack(side="bottom", fill="x")
        btns = ttk.Frame(foot)
        btns.pack(fill="x", pady=6)
        ttk.Button(btns, text="Cerrar todas", command=self.close_all).pack(side="left")
        self.far_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(foot, text="Buscar también caras lejanas (más lento)", variable=self.far_var).pack(
            anchor="w", pady=(2, 0))
        ttk.Label(foot, text=HELP_TEXT, style="Suave.TLabel", wraplength=340, justify="left").pack(anchor="w",
                                                                                                  pady=(4, 0))
        self.tree = ttk.Treeview(left, columns=("estado",), show="tree headings", selectmode="extended", height=10)
        self.tree.heading("#0", text="Cámara", anchor="w")
        self.tree.heading("estado", text="Estado", anchor="w")
        self.tree.column("#0", width=190)
        self.tree.column("estado", width=190)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        right = tk.Frame(self.tab, bg="#111")
        right.pack(side="right", fill="both", expand=True)
        self.canvas = tk.Label(right, bg="#111", fg="#c8ced8", justify="center",
                               font=(estilo.familia(self.root), 12))
        self.canvas.pack(fill="both", expand=True)

    # ---------------- selección ----------------
    def _on_select(self, _event=None) -> None:
        self.chosen = {self._tree_ids[i] for i in self.tree.selection() if i in self._tree_ids}
        self._gone &= self.chosen

    def close_all(self) -> None:
        self.tree.selection_set(())
        self.chosen = set()

    # ---------------- ciclo ----------------
    def _agent(self):
        getter = getattr(self.app, "agent_of", None)
        return getter() if getter else None

    def visible(self) -> bool:
        nb = self.notebook
        try:
            return nb is not None and nb.select() == str(self.tab)
        except Exception:  # noqa: BLE001 - la ventana se está cerrando
            return False

    def _tick(self) -> None:
        try:
            self.step(time.monotonic())
        except Exception:
            log.exception("Identidad reservada")
        try:
            self.root.after(DRAW_MS, self._tick)
        except Exception:  # noqa: BLE001 - la ventana se cerró
            self.stop()

    def step(self, now: float) -> None:
        agent = self._agent()
        shown = self.visible()
        if agent is not None and now - self._list_at >= LIST_EVERY_S:
            self._list_at = now
            self._fill(getattr(agent, "_catalog", None) or [])
        if shown:
            self._hidden_since = None
        elif self._hidden_since is None:
            self._hidden_since = now
        asleep = not shown and now - self._hidden_since >= HIDE_STOP_S
        want = set() if asleep else set(self.chosen)
        for cid in list(self.workers):
            if cid not in want:
                self.workers.pop(cid).stop()  # no se espera: la ventana sigue respondiendo
        far = bool(self.far_var.get())
        for w in self.workers.values():
            w.active = shown
            w.far = far
        missing = want - set(self.workers) - self._pending - self._gone
        if missing and agent is not None and getattr(agent, "client", None) is not None and now >= self._retry_at:
            self._pending |= missing
            ids = sorted(missing)
            self.app.bg.run(lambda: agent.client.view(ids), lambda cfgs, a=set(ids): self._opened(cfgs, a, agent),
                            lambda exc, a=set(ids): self._open_failed(exc, a))
        if shown:
            self._draw()

    def _opened(self, cfgs: list[dict], asked: set[int], agent) -> None:
        """Llegó cómo conectarse: se abren las que siguen elegidas (con la IA de la app, compartida)."""
        from core.pose import build_pose

        self._pending -= asked
        got = set()
        for cfg in cfgs or []:
            cid = cfg.get("id")
            got.add(cid)
            if cid not in self.chosen or cid in self.workers or "connection" not in cfg:
                continue
            w = PrivateViewWorker(cfg, lambda: agent._detector("yolo", {}), build_pose, far=bool(self.far_var.get()))
            w.active = self.visible()
            w.start()
            self.workers[cid] = w
        self._gone |= (asked - got) & self.chosen

    def _open_failed(self, exc: Exception, asked: set[int]) -> None:
        log.warning("Identidad reservada: no se pudieron abrir las cámaras (%s); se reintenta", exc)
        self._pending -= asked
        self._retry_at = time.monotonic() + RETRY_S

    def stop(self, wait: float = 0.0) -> None:
        workers = list(self.workers.values())
        self.workers.clear()
        for w in workers:
            w.stop()
        end = time.monotonic() + wait
        for w in workers:
            for t in (w.ai_thread, w.thread):
                if t.is_alive() and time.monotonic() < end:
                    t.join(max(0.0, end - time.monotonic()))

    # ---------------- lista ----------------
    def _state(self, cid: int) -> str:
        w = self.workers.get(cid)
        if w is not None:
            return w.text()
        if cid in self._gone:
            return "No disponible"
        if cid in self.chosen:
            return "Abriendo..."
        return ""

    def _fill(self, catalog: list[dict]) -> None:
        cams = [(c["id"], c.get("client_name") or "", c.get("name") or f"Cámara {c['id']}") for c in catalog]
        if cams != self._known:
            self.tree.delete(*self.tree.get_children())
            self._tree_ids, self._cam_rows = {}, {}
            groups: dict[str, str] = {}
            for cid, client, name in cams:
                if client not in groups:
                    groups[client] = self.tree.insert("", "end", text=client or "Sin cliente", open=True)
                row = self.tree.insert(groups[client], "end", text=name, values=("",))
                self._tree_ids[row] = cid
                self._cam_rows[cid] = row
            self._known = cams
            rows = [self._cam_rows[c] for c in self.chosen if c in self._cam_rows]
            self.chosen &= set(self._cam_rows)
            self.tree.selection_set(rows)
        for cid, row in self._cam_rows.items():
            st = self._state(cid)
            if self.tree.set(row, "estado") != st:
                self.tree.set(row, "estado", st)

    # ---------------- dibujo ----------------
    def tiles(self) -> list:
        names = {cid: (f"{client} - {name}" if client else name) for cid, client, name in self._known}
        order = {cid: i for i, (cid, _c, _n) in enumerate(self._known)}
        out = []
        for cid in sorted(self.chosen, key=lambda c: order.get(c, 10 ** 9)):
            w = self.workers.get(cid)
            out.append((names.get(cid, f"Cámara {cid}"), w.display if w is not None else None, self._state(cid)))
        return out

    def _draw(self) -> None:
        tiles = self.tiles()
        if not tiles:
            if not self._empty:
                self._empty, self._photo = True, None
                self.canvas.configure(image="", text=EMPTY_TEXT)
            return
        if self._empty:
            self._empty = False
            self.canvas.configure(text="")
        w, h = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        img = mosaic(tiles, (w - 4, h - 4) if w > 1 and h > 1 else None)
        if w > 1 and h > 1:
            img = fit(img, w, h)
        ok, ppm = cv2.imencode(".ppm", img)
        if ok:
            self._photo = self.tk.PhotoImage(data=ppm.tobytes())
            self.canvas.configure(image=self._photo)


def install(app, notebook) -> IdentidadReservada:
    """Pone la pestaña justo después de «En vivo» (o al final si no está)."""
    tab = app.ttk.Frame(notebook)
    live = getattr(app.v, "live_tab", None)
    if live is not None and str(live) in notebook.tabs():
        notebook.insert(notebook.index(live) + 1, tab, text=TAB_TEXT)
    else:
        notebook.add(tab, text=TAB_TEXT)
    app.tab_identity = tab
    return IdentidadReservada(app, tab)

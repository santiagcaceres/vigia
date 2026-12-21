"""El clip del grabador llega después y reemplaza al de la máquina (15 dic, el dueño: «probá esperar, 2 minutos,
luego 3 y así hasta que llegue fluido, siempre con la IA aplicada»).

La alerta sale enseguida con el clip que arma la máquina (unas 5 imágenes por segundo: se ve «a saltos»). El del
grabador (la grabación de verdad, fluida) se le pide minutos después, cuando ya lo tiene (`tests/
test_clip_del_grabador.py`: la máquina), y reemplaza al otro: acá, el servidor (otro archivo, la versión del clip, el
aviso a las apps) y la app (lo vuelve a bajar y a analizar con la IA).
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from server.db import Event, StaleFile, utcnow
from server.main import Settings, create_app

JPG = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
NOW = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _app(tmp_path, db_url, **kw):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password="clave-admin-123",
                               serve_public=False, **kw))


def _setup(c):
    c.post("/api/login", json={"username": "admin", "password": "clave-admin-123"})
    cl = c.post("/api/clients", json={"name": "Farmacia"}).json()
    ag = c.post("/api/agents", json={"name": "central", "client_id": None}).json()
    cam = c.post("/api/cameras", json={"client_id": cl["id"], "agent_id": ag["id"], "name": "Salón", "host": "h",
                                       "password": "x", "mode": "vivo"}).json()
    pc = c.post("/api/agent/session").json()["token"]  # la app de un usuario (recibe el aviso de que algo cambió)
    return {"X-Agent-Token": ag["token"]}, cam, {"X-Agent-Token": pc}


def _event(c, h, cam, uid, minutes_ago=5, clip_of=None):
    meta = {"uuid": uid, "camera_id": cam["id"], "type": "mano_bolsillo", "description": "mano al bolsillo #7",
            "track_id": 7, "video_ts": 0.0, "occurred_at": (NOW - timedelta(minutes=minutes_ago)).isoformat(),
            "bbox": [1, 2, 3, 4], "frame_size": [640, 360], "features": {}, "alert": True,
            **({"clip_of": clip_of} if clip_of else {})}
    r = c.post("/api/agent/events", headers=h, data={"meta": json.dumps(meta)},
               files={"snapshot": ("s.jpg", JPG, "image/jpeg")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _clip(c, h, uid, source, offset, data: bytes, replace: bool = False):
    up = c.post(f"/api/agent/events/{uid}/clip-upload", headers=h, **({"json": {"replace": True}} if replace else {}))
    assert up.status_code == 200, up.text
    assert c.put(up.json()["upload_url"], content=data, headers={"Content-Type": "video/mp4"}).status_code < 300
    body = {"source": source, "offset_s": offset, **({"replace": True} if replace else {})}
    r = c.post(f"/api/agent/events/{uid}/clip-done", headers=h, json=body)
    assert r.status_code == 200, r.text
    return up.json()["upload_url"]


def _rev(c, pc) -> tuple[str, str]:
    """(lo que cambia cuando a una alerta le llega un clip, lo que cambia cuando llega o se revisa una alerta)."""
    st = c.post("/api/agent/status", headers=pc, json={"cameras": []}).json()
    return st["clips_rev"], st["alerts_rev"]


def _files(tmp_path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "data").rglob("*.mp4"))


CRON = {"Authorization": "Bearer cron"}


def _pasan_minutos(c, minutes: float) -> None:
    """Como si los clips reemplazados lo hubieran sido hace `minutes` minutos."""
    with c.app.state.Session() as s:
        s.query(StaleFile).update({"at": utcnow() - timedelta(minutes=minutes)})
        s.commit()


def _pendientes(c) -> list[str]:
    with c.app.state.Session() as s:
        return sorted(r.path.rsplit("/", 1)[-1] for r in s.query(StaleFile))


def test_el_clip_del_grabador_reemplaza_al_de_la_maquina(tmp_path, db_url):
    with TestClient(_app(tmp_path, db_url, cron_secret="cron")) as c:
        h, cam, pc = _setup(c)
        uid = "a" * 32
        eid = _event(c, h, cam, uid)
        r0 = _rev(c, pc)
        e = c.get(f"/api/events/{eid}").json()
        assert e["clip_url"] is None and e["clip_rev"] == 0
        # a los segundos: el clip que armó la máquina
        _clip(c, h, uid, "buffer", 10.2, b"clip de la maquina")
        e = c.get(f"/api/events/{eid}").json()
        assert e["clip_source"] == "buffer" and e["clip_rev"] == 1 and e["clip_offset_s"] == 10.2
        assert c.get(e["clip_url"]).content == b"clip de la maquina"
        r1 = _rev(c, pc)
        # la app de quien mira esa alerta la vuelve a pedir (ya tiene su clip); la lista de alertas no cambió
        assert r1[0] != r0[0] and r1[1] == r0[1]
        assert _files(tmp_path) == [f"{uid}.mp4"]
        viejo = e["clip_url"]
        # a los minutos: el del grabador. Va a otro archivo
        url = _clip(c, h, uid, "nvr", 11.4, b"clip fluido del grabador", replace=True)
        assert f"{uid}-g.mp4" in url
        e = c.get(f"/api/events/{eid}").json()
        assert e["clip_source"] == "nvr" and e["clip_rev"] == 2 and e["clip_offset_s"] == 11.4
        # el link lleva la versión (el navegador guarda por 10 minutos a dónde llevaba el de antes)...
        assert e["clip_url"] == f"/api/events/{eid}/clip?v=2" and viejo == f"/api/events/{eid}/clip"
        assert c.get(e["clip_url"]).content == b"clip fluido del grabador"
        assert c.get(viejo).content == b"clip fluido del grabador"  # (el de antes, pedido de nuevo, da el nuevo)
        # ...y el archivo anterior no se borra en el acto: una página abierta lo puede estar usando
        assert _files(tmp_path) == [f"{uid}-g.mp4", f"{uid}.mp4"] and _pendientes(c) == [f"{uid}.mp4"]
        assert c.get("/api/cron/vigilante", headers=CRON).status_code == 200
        assert _files(tmp_path) == [f"{uid}-g.mp4", f"{uid}.mp4"]  # (todavía no pasaron los 15 minutos)
        _pasan_minutos(c, 16)
        assert c.get("/api/cron/vigilante", headers=CRON).status_code == 200
        assert _files(tmp_path) == [f"{uid}-g.mp4"] and _pendientes(c) == []
        assert c.get(e["clip_url"]).content == b"clip fluido del grabador"
        r2 = _rev(c, pc)
        assert r2[0] != r1[0] and r2[1] == r1[1] and _rev(c, pc) == r2  # avisa una vez; sin cambios, igual
        # una máquina (o una PC sin usuario) no lo recibe: no le sirve
        assert "clips_rev" not in c.post("/api/agent/status", headers=h, json={"cameras": []}).json()
        # en la lista también
        item = next(x for x in c.get("/api/events").json()["items"] if x["id"] == eid)
        assert item["clip_source"] == "nvr" and item["clip_rev"] == 2
        # la etiqueta que ya tenía no se toca, y etiquetar después anda igual
        assert c.patch(f"/api/events/{eid}", json={"label": "normal"}).json()["clip_rev"] == 2


def test_el_reemplazo_no_se_registra_si_el_archivo_no_llego(tmp_path, db_url):
    with TestClient(_app(tmp_path, db_url)) as c:
        h, cam, _pc = _setup(c)
        uid = "b" * 32
        eid = _event(c, h, cam, uid)
        _clip(c, h, uid, "buffer", 10.0, b"clip de la maquina")
        # pide dónde subirlo y no lo sube (se cortó): la alerta sigue con el clip de la máquina, entero
        assert c.post(f"/api/agent/events/{uid}/clip-upload", headers=h, json={"replace": True}).status_code == 200
        r = c.post(f"/api/agent/events/{uid}/clip-done", headers=h, json={"source": "nvr", "replace": True})
        assert r.status_code == 409
        e = c.get(f"/api/events/{eid}").json()
        assert e["clip_source"] == "buffer" and e["clip_rev"] == 1
        assert c.get(e["clip_url"]).content == b"clip de la maquina"
        # una alerta que no existe, o de otra máquina: 404 (también el reemplazo)
        otro = c.post("/api/agents", json={"name": "otra", "client_id": None}).json()
        for hh, u in ((h, "c" * 32), ({"X-Agent-Token": otro["token"]}, uid)):
            assert c.post(f"/api/agent/events/{u}/clip-upload", headers=hh, json={"replace": True}).status_code == 404
            assert c.post(f"/api/agent/events/{u}/clip-done", headers=hh,
                          json={"source": "nvr", "replace": True}).status_code == 404


def test_una_maquina_sin_actualizar_sigue_como_antes(tmp_path, db_url):
    """Sin `replace` (las máquinas de antes del 15 dic): un solo clip, en el archivo de siempre. Y si el del grabador
    llega sin que hubiera uno de la máquina (no se pudo armar), queda ese."""
    with TestClient(_app(tmp_path, db_url)) as c:
        h, cam, _pc = _setup(c)
        uid = "d" * 32
        eid = _event(c, h, cam, uid)
        up = c.post(f"/api/agent/events/{uid}/clip-upload", headers=h).json()  # (sin cuerpo, como siempre)
        c.put(up["upload_url"], content=b"del grabador, a la antigua", headers={"Content-Type": "video/mp4"})
        assert c.post(f"/api/agent/events/{uid}/clip-done", headers=h, json={"source": "nvr"}).status_code == 200
        e = c.get(f"/api/events/{eid}").json()
        assert e["clip_source"] == "nvr" and e["clip_rev"] == 1 and _files(tmp_path) == [f"{uid}.mp4"]
        assert e["clip_url"] == f"/api/events/{eid}/clip"
        uid2 = "e" * 32
        eid2 = _event(c, h, cam, uid2)
        _clip(c, h, uid2, "nvr", 9.0, b"solo el del grabador", replace=True)
        e = c.get(f"/api/events/{eid2}").json()
        assert e["clip_source"] == "nvr" and e["clip_rev"] == 1 and e["clip_url"] == f"/api/events/{eid2}/clip"
        assert c.get(e["clip_url"]).content == b"solo el del grabador"
        assert _pendientes(c) == []  # (no había nada que reemplazar)
        # el mismo clip registrado dos veces (la máquina reintentó): no se anota para borrar el que está en uso
        assert c.post(f"/api/agent/events/{uid2}/clip-done", headers=h,
                      json={"source": "nvr", "replace": True}).status_code == 200
        assert _pendientes(c) == [] and _files(tmp_path) == [f"{uid}.mp4", f"{uid2}-g.mp4"]
        assert c.get(f"/api/events/{eid2}").json()["clip_rev"] == 1  # (y sigue siendo la misma versión)


def test_en_un_video_con_varias_alertas_se_ve_el_clip_nuevo(tmp_path, db_url):
    """Con `VIGIA_CLIPS_JUNTOS=si` varias alertas comparten el clip: el del grabador reemplaza al de cada una, y la
    fila del video dice de dónde viene el que se ve y su versión."""
    with TestClient(_app(tmp_path, db_url)) as c:
        h, cam, _pc = _setup(c)
        a, b = "f" * 32, "g" * 32
        ea = _event(c, h, cam, a, minutes_ago=6)
        _event(c, h, cam, b, minutes_ago=5, clip_of=a)
        for u, off in ((a, 10.0), (b, 14.0)):
            _clip(c, h, u, "buffer", off, b"clip de la maquina")
        item = next(x for x in c.get("/api/events").json()["items"] if x["id"] == ea)
        assert len(item["group"]) == 2 and item["clip_source"] == "buffer" and item["clip_rev"] == 1
        for u, off in ((a, 11.0), (b, 15.0)):
            _clip(c, h, u, "nvr", off, b"clip fluido del grabador", replace=True)
        item = next(x for x in c.get("/api/events").json()["items"] if x["id"] == ea)
        assert item["clip_source"] == "nvr" and item["clip_rev"] == 2
        assert [m["clip_offset_s"] for m in item["group"]] == [11.0, 15.0]
        assert item["clip_url"].endswith("/clip?v=2")
        assert c.get(item["clip_url"]).content == b"clip fluido del grabador"
        assert _pendientes(c) == [f"{a}.mp4", f"{b}.mp4"]


def test_al_borrar_la_alerta_se_borra_el_clip_que_tenga(tmp_path, db_url):
    with TestClient(_app(tmp_path, db_url, cron_secret="cron")) as c:
        h, cam, _pc = _setup(c)
        uid = "h" * 32
        _event(c, h, cam, uid)
        _clip(c, h, uid, "buffer", 10.0, b"clip de la maquina")
        _clip(c, h, uid, "nvr", 11.0, b"clip fluido del grabador", replace=True)
        with c.app.state.Session() as s:
            assert s.query(Event).filter_by(uuid=uid).one().clip_path.endswith(f"{uid}-g.mp4")
        assert c.post("/api/cameras/delete", json={"camera_ids": [cam["id"]], "con_alertas": True}).status_code == 200
        # se van los dos: el del grabador y el de la máquina, que esperaba para borrarse (lo anotado se olvida en la
        # limpieza)
        assert _files(tmp_path) == []
        _pasan_minutos(c, 20)
        assert c.get("/api/cron/cleanup", headers=CRON).status_code == 200
        assert _files(tmp_path) == [] and _pendientes(c) == []


def test_la_limpieza_no_pierde_archivos_ni_borra_un_clip_en_uso(tmp_path, db_url):
    """Si el almacenamiento no pudo borrar, lo anotado queda para la vuelta siguiente (si no, el video de una
    persona quedaría guardado para siempre sin que nada lo encuentre); y un archivo que volvió a ser el clip de una
    alerta no se borra."""
    from server.storage import StorageError
    with TestClient(_app(tmp_path, db_url, cron_secret="cron")) as c:
        h, cam, _pc = _setup(c)
        uid = "j" * 32
        eid = _event(c, h, cam, uid)
        _clip(c, h, uid, "buffer", 10.0, b"clip de la maquina")
        _clip(c, h, uid, "nvr", 11.0, b"clip fluido del grabador", replace=True)
        _pasan_minutos(c, 20)
        storage = c.app.state.storage
        real = storage.remove

        def falla(paths, strict=False):
            if strict:
                raise StorageError("Supabase Storage (borrar) respondió 503")
            return real(paths)
        storage.remove = falla
        try:
            assert c.get("/api/cron/vigilante", headers=CRON).status_code == 200
            assert _pendientes(c) == [f"{uid}.mp4"] and _files(tmp_path) == [f"{uid}-g.mp4", f"{uid}.mp4"]
        finally:
            storage.remove = real
        assert c.get("/api/cron/vigilante", headers=CRON).status_code == 200
        assert _pendientes(c) == [] and _files(tmp_path) == [f"{uid}-g.mp4"]
        # una máquina vieja vuelve a registrar el clip en el archivo de siempre (y el del grabador queda anotado)
        _clip(c, h, uid, "buffer", 10.0, b"clip de la maquina otra vez")
        _clip(c, h, uid, "nvr", 11.0, b"clip fluido otra vez", replace=True)  # (el de siempre, anotado)
        _clip(c, h, uid, "buffer", 10.0, b"clip de la maquina, tercera")  # (el «-g», anotado; el de siempre, en uso)
        _pasan_minutos(c, 20)
        assert c.get("/api/cron/vigilante", headers=CRON).status_code == 200
        assert _pendientes(c) == [] and _files(tmp_path) == [f"{uid}.mp4"]
        assert c.get(c.get(f"/api/events/{eid}").json()["clip_url"]).content == b"clip de la maquina, tercera"


def test_un_clip_registrado_sin_version_reemplazado_pasa_a_la_2(tmp_path, db_url):
    """El clip de la máquina llegó con el servidor de antes (sin `clip_rev`) y el del grabador con el nuevo: la app
    tiene que ver que es otro (si no, usaría el que ya bajó). Y un reemplazo sin el segundo de la alerta no se queda
    con el del clip anterior."""
    with TestClient(_app(tmp_path, db_url)) as c:
        h, cam, _pc = _setup(c)
        uid = "k" * 32
        eid = _event(c, h, cam, uid)
        _clip(c, h, uid, "buffer", 10.0, b"clip de la maquina")
        with c.app.state.Session() as s:
            ev = s.get(Event, eid)
            ev.meta = {k: v for k, v in (ev.meta or {}).items() if k != "clip_rev"}
            s.commit()
        assert c.get(f"/api/events/{eid}").json()["clip_rev"] == 0
        _clip(c, h, uid, "nvr", None, b"clip fluido del grabador", replace=True)
        e = c.get(f"/api/events/{eid}").json()
        assert e["clip_rev"] == 2 and e["clip_url"].endswith("?v=2") and e["clip_offset_s"] is None


# ------------------------------------------------------------------ la app: la pestaña «Alertas» (con Tk)
def _tk():
    import os

    import pytest
    tk = pytest.importorskip("tkinter")
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla (correr con xvfb-run)")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"sin Tk: {exc}")
    return tk, root


def _video(path, seconds: float, fps: int) -> bytes:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(int(seconds * fps)):
        img = np.full((360, 640, 3), 60, np.uint8)
        x = 20 + int(i / fps * 40)
        cv2.rectangle(img, (x, 100), (x + 60, 300), (255, 255, 255), -1)
        vw.write(img)
    vw.release()
    return path.read_bytes()


def _pump(root, cond, secs=8.0):
    import time
    end = time.time() + secs
    while time.time() < end and not cond():
        root.update()
        time.sleep(0.02)
    root.update()
    return cond()


class _Alertas:
    """La pestaña «Alertas» de la app con un servidor de mentira: una alerta recién llegada, con el clip que armó la
    máquina (10 s, a 10 imágenes por segundo) y, cuando la prueba lo dice, el del grabador (12 s, a 25)."""

    def __init__(self, tk, root, tmp_path, eid: int, clip: bool = True, api=None, alerts: list | None = None,
                 cameras: list | None = None):
        import time
        import types
        from tkinter import ttk

        import agent.oficina as of
        from agent import estilo
        self.of, self.root, self.eid = of, root, eid
        for f in (of.clip_file({"id": eid, "clip_rev": 1}), of.clip_file({"id": eid, "clip_rev": 2})):
            f.unlink(missing_ok=True)
        root.geometry("1366x698+0+0")
        estilo.aplicar(root)
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        self.maquina = _video(tmp_path / "maquina.mp4", 10.0, 10)
        self.grabador = _video(tmp_path / "grabador.mp4", 12.0, 25)
        self.downloads: list[str] = []
        self.gets: list[str] = []
        self.calls: list[str] = []  # los clips que analizó la IA de esta PC
        self.toasts: list[str] = []
        self.event = {
            "id": eid, "type": "mano_bolsillo", "client_name": "Farmacia", "camera_name": "Salón", "camera_id": 3,
            "occurred_at": (datetime.now(timezone.utc) - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "description": "Persona #7: mano al bolsillo", "source": "vivo", "video_ts": 4000.0, "features": {},
            "bbox": [220, 100, 280, 300], "frame_size": [640, 360], "snapshot_url": None, "label": None,
            "clip_url": None, "clip_source": None, "clip_rev": 0, "clip_offset_s": None}
        if clip:
            self.llega_el_de_la_maquina()

        def download(url):
            self.downloads.append(url)
            return self.grabador if url.endswith("?v=2") else self.maquina

        def get(path, **_k):
            self.gets.append(path)
            if path == f"/api/events/{eid}":
                return dict(self.event)
            other = next((x for x in self.o.alerts if path == f"/api/events/{x['id']}"), None)
            assert other is not None, path
            return dict(other)
        o = of.Oficina.__new__(of.Oficina)
        o.tk, o.ttk = tk, ttk
        o.v = types.SimpleNamespace(root=root, notebook=nb, open=True)
        o.notebook = nb
        o.clients = []
        o.cameras = cameras or [{"id": 3, "nvr_clips": True, "zones": []}, {"id": 4, "nvr_clips": False, "zones": []}]
        o.api = api or types.SimpleNamespace(download=download, get=get)  # (`api`: el servidor de verdad)
        def run(fn, done=None, fail=None):  # (en el acto, como si la red contestara al instante)
            try:
                out = fn()
            except Exception as exc:  # noqa: BLE001
                if fail is None:
                    raise
                return fail(exc)
            return done(out) if done else out
        o.bg = types.SimpleNamespace(run=run)
        o.load_alerts = lambda *a, **k: None
        o.agent_of = None
        o.toasts = types.SimpleNamespace(show=lambda text, **k: self.toasts.append(text))
        o.tab_clients = ttk.Frame(nb)
        nb.add(o.tab_clients, text="Clientes")
        o.tab_alerts = ttk.Frame(nb, padding=8)
        nb.add(o.tab_alerts, text="Alertas")
        o._build_alerts()
        nb.select(o.tab_alerts)
        root.update()
        self.o, self.p = o, o.player

        def analyze(path, detector, pose, fps=5.0, detection=None, stop=None, on_frame=None, **kw):
            self.calls.append(path)
            recs = []
            n = 60 if path.endswith("_2.mp4") else 50  # (5 por segundo: el del grabador dura 12 s)
            for i in range(n):
                if stop is not None and stop.is_set():
                    raise RuntimeError("se frenó")
                t = round(i * 0.2, 1)
                x = 20 + int(t * 40)
                rec = {"t": t, "w": 640, "h": 360, "people": [{"id": 7, "box": [x, 100, x + 60, 300], "kp": None}],
                       "bags": []}
                recs.append(rec)
                on_frame(rec)
                time.sleep(0.004)
            return {"frames": recs, "duration_s": n / 5}
        self.p.analyze_fn, self.p.ai_setup = analyze, lambda: (None, None)
        # otra alerta, vieja y sin clip, para poder irse y volver
        self.otra = {**self.event, "id": eid + 1, "occurred_at": "2026-11-10T18:57:00Z", "clip_url": None,
                     "clip_source": None, "clip_rev": 0, "camera_id": 4}
        o.alerts = alerts if alerts is not None else [dict(self.event), self.otra]
        for a in o.alerts:
            o.al_tree.insert("", "end", iid=str(a["id"]), values=("", "", "", "", ""))

    # ---- lo que hace el servidor ----
    def llega_el_de_la_maquina(self) -> None:
        self.event.update(clip_url=f"/api/events/{self.eid}/clip", clip_source="buffer", clip_rev=1, clip_offset_s=5.0)

    def llega_el_del_grabador(self) -> None:
        self.event.update(clip_url=f"/api/events/{self.eid}/clip?v=2", clip_source="nvr", clip_rev=2,
                          clip_offset_s=7.0)

    # ---- lo que hace quien usa la app ----
    def elegir(self, eid: int | None = None) -> None:
        self.o.al_tree.selection_set(str(eid or self.eid))
        self.root.update()

    def abierto(self, rev: int) -> bool:
        p = self.p
        return _pump(self.root, lambda: p.key == (self.eid, rev) and p.reader is not None and p.ai_done)

    def texto(self) -> str:
        return str(self.o.al_desc.cget("text"))

    def cerrar(self) -> None:
        self.p.clear()
        for rev in (1, 2):
            self.of.clip_file({"id": self.eid, "clip_rev": rev}).unlink(missing_ok=True)


def test_la_app_cambia_al_video_del_grabador_y_lo_analiza_con_la_ia(tmp_path):
    import os

    import pytest
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 910000 + os.getpid() % 80000)
        of, p, eid = a.of, a.p, a.eid
        f1, f2 = of.clip_file({"id": eid, "clip_rev": 1}), of.clip_file({"id": eid, "clip_rev": 2})
        # la alerta recién llegada: el clip que armó la máquina, con la IA de esta PC
        a.elegir()
        assert a.abierto(1)
        assert a.downloads == [f"/api/events/{eid}/clip"] and a.calls == [str(f1)] and f1.exists()
        assert p.duration == pytest.approx(10.0, abs=0.3) and p.offset == 5.0 and p.pos == pytest.approx(1.0)
        assert "Video armado por la máquina: si el grabador entrega el suyo" in a.texto()
        assert a.gets  # (al elegirla se la pidió de nuevo: la lista podía ser de hace un rato)
        # se queda mirando 1,5 s después de la alerta, en pausa
        p.seek(6.5)
        _pump(root, lambda: False, 0.3)
        # a los minutos el grabador entregó su clip y el servidor avisa (viene con el estado, cada 10 s)
        a.llega_el_del_grabador()
        gets = len(a.gets)
        a.o.remote_changed({"clips"})
        assert a.abierto(2)
        # se bajó el nuevo, lo analizó la IA de nuevo (siempre con la IA) y quedó en el mismo momento: 1,5 s después
        assert len(a.gets) == gets + 1 and a.downloads[-1] == f"/api/events/{eid}/clip?v=2"
        assert a.calls == [str(f1), str(f2)] and len(p.records) == 60
        assert p.duration == pytest.approx(12.0, abs=0.3) and p.offset == 7.0 and p.pos == pytest.approx(8.5)
        assert not p.playing and p.shown is not None
        assert "Video del grabador." in a.texto() and "armado por la máquina" not in a.texto()
        assert a.toasts == ["Llegó el video del grabador (más nítido)"]
        assert a.o.alerts[0]["clip_rev"] == 2 and a.o.alerts[0] is p.event  # (la de la lista quedó al día)
        assert f2.exists() and not f1.exists()  # (el anterior ya no hace falta en esta PC)
        # otro aviso del servidor (el clip de otra alerta): a esta ya no le va a llegar nada, no se pide más
        a.o.remote_changed({"clips"})
        assert len(a.gets) == gets + 1
        # irse a otra alerta y volver: ni se baja ni se analiza de nuevo
        a.elegir(eid + 1)
        assert p.key == (eid + 1, 0) and "El clip todavía no llegó" in str(p.status.cget("text"))
        a.elegir()
        assert a.abierto(2)
        assert len(a.calls) == 2 and a.downloads.count(f"/api/events/{eid}/clip?v=2") == 1
        assert p.pos == pytest.approx(3.0)  # (como al abrir: 4 s antes de la alerta)
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_con_el_video_corriendo_no_se_corta_se_cambia_al_pausar(tmp_path):
    import os

    import pytest
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 920000 + os.getpid() % 70000)
        p, eid = a.p, a.eid
        a.elegir()
        assert a.abierto(1)
        p.play()
        assert _pump(root, lambda: p.pos > 1.6)
        a.llega_el_del_grabador()
        a.o.remote_changed({"clips"})
        _pump(root, lambda: False, 0.4)
        # sigue el mismo video, corriendo; el nuevo ya se bajó (el cambio va a ser al instante) y lo dice
        assert p.key == (eid, 1) and p.playing and len(a.calls) == 1
        assert a.downloads == [f"/api/events/{eid}/clip", f"/api/events/{eid}/clip?v=2"]
        assert "se cambia al pausar o al terminar" in a.texto() and a.toasts == []
        # otra vuelta del estado mientras tanto: no baja nada más
        a.o.remote_changed({"clips"})
        _pump(root, lambda: False, 0.2)
        assert len(a.downloads) == 2 and p.key == (eid, 1)
        # pausa: ahora sí, en el mismo momento
        p.pause()
        rel = p.pos - p.offset
        assert a.abierto(2)
        assert not p.playing and p.pos == pytest.approx(7.0 + rel, abs=0.05) and len(a.calls) == 2
        assert len(a.downloads) == 2 and "Video del grabador." in a.texto()
        assert a.toasts == ["Llegó el video del grabador (más nítido)"]
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_si_el_video_llega_al_final_se_cambia_y_queda_como_al_abrir(tmp_path):
    import os

    import pytest
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 930000 + os.getpid() % 60000)
        p = a.p
        a.elegir()
        assert a.abierto(1)
        p.seek(p.duration - 0.5)
        p.play()
        a.llega_el_del_grabador()
        a.o.remote_changed({"clips"})
        assert a.abierto(2)  # (terminó solo, a los 0,5 s)
        assert not p.playing and p.pos == pytest.approx(3.0) and p.offset == 7.0
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_una_alerta_elegida_antes_de_que_llegue_su_clip_lo_muestra_cuando_llega(tmp_path):
    import os

    import pytest
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 940000 + os.getpid() % 50000, clip=False)
        p, eid = a.p, a.eid
        a.elegir()
        _pump(root, lambda: False, 0.5)
        assert p.reader is None and "El clip todavía no llegó" in str(p.status.cget("text")) and a.downloads == []
        assert a.texto().endswith("mano al bolsillo")  # (sin clip no dice de dónde viene)
        # a los segundos llega el de la máquina: se baja solo, sin volver a elegir la alerta
        a.llega_el_de_la_maquina()
        a.o.remote_changed({"clips"})
        assert a.abierto(1)
        assert a.downloads == [f"/api/events/{eid}/clip"] and p.duration == pytest.approx(10.0, abs=0.3)
        assert "Video armado por la máquina" in a.texto()
        # y a los minutos, el del grabador
        a.llega_el_del_grabador()
        a.o.remote_changed({"clips"})
        assert a.abierto(2)
        assert p.duration == pytest.approx(12.0, abs=0.3) and p.pos == pytest.approx(3.0)
        # al recargar la lista (llegó otra alerta) no cambia nada: es la misma versión
        n = len(a.calls)
        a.o._clip_update(dict(a.event))
        _pump(root, lambda: False, 0.2)
        assert len(a.calls) == n and p.key == (eid, 2)
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_una_alerta_de_una_lista_de_hace_rato_se_pone_al_dia_al_elegirla(tmp_path):
    """La lista se trajo cuando la alerta tenía el clip de la máquina y no se volvió a traer; el del grabador llegó
    después (aunque sea horas después: una máquina sin conexión sube lo que tenía al volver). El link de la lista
    lleva igual al clip nuevo, pero con el segundo de la alerta del anterior: el cartel y el recuadro quedarían
    corridos. Al elegirla, la app la vuelve a pedir ANTES de bajar el clip: baja una sola vez el que va."""
    import os
    import time
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 960000 + os.getpid() % 30000)
        p, eid = a.p, a.eid
        hace_3h = (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        a.event["occurred_at"] = a.o.alerts[0]["occurred_at"] = hace_3h
        a.o._al_at, a.o._al_item_at = time.time() - 60, {}
        a.llega_el_del_grabador()  # (en el servidor: la lista de la app sigue diciendo «el de la máquina»)
        # el servidor de verdad manda el clip que tenga la alerta, lleve o no la versión el link
        a.o.api.download = lambda url: (a.downloads.append(url), a.grabador)[1]
        a.elegir()
        assert a.abierto(2)
        assert len(a.gets) == 1 and a.downloads == [f"/api/events/{eid}/clip?v=2"] and len(a.calls) == 1
        assert p.offset == 7.0 and "Video del grabador." in a.texto() and a.o.alerts[0]["clip_rev"] == 2
        assert a.toasts == []  # (no es un cambio a la vista: se abrió directo el que va)
        # una de una cámara que no le pide el clip al grabador (o que va por un link): se baja sin preguntar
        for cam in ({"id": 4, "nvr_clips": False, "zones": []}, {"id": 4, "nvr_clips": True, "has_source_url": True}):
            a.o.cameras[1] = cam
            otra = {**a.otra, "occurred_at": hace_3h, "clip_url": f"/api/events/{eid + 1}/clip",
                    "clip_source": "buffer", "clip_rev": 1, "clip_offset_s": 5.0}
            a.o.alerts[1] = otra
            a.elegir(eid + 1)
            assert _pump(root, lambda: p.key == (eid + 1, 1) and p.reader is not None)
            assert len(a.gets) == 1 and a.texto().endswith("Video armado por la máquina.")
            a.elegir()
            assert a.abierto(2)
    finally:
        if a is not None:
            a.cerrar()
            a.of.clip_file({"id": a.eid + 1, "clip_rev": 1}).unlink(missing_ok=True)
        root.destroy()


def test_si_falla_la_bajada_del_video_nuevo_queda_el_que_se_veia(tmp_path):
    """Llega el del grabador pero la bajada falla (corte, el servidor ocupado): el clip que se estaba revisando no
    se suelta, y con el próximo aviso del servidor se vuelve a probar."""
    import os

    import pytest
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 970000 + os.getpid() % 20000)
        p, eid = a.p, a.eid
        a.elegir()
        assert a.abierto(1)
        p.seek(6.0)
        _pump(root, lambda: False, 0.2)
        a.llega_el_del_grabador()
        real = a.o.api.download

        def cortado(url):
            a.downloads.append(url)
            raise OSError("se cortó internet")
        a.o.api.download = cortado
        a.o.remote_changed({"clips"})
        _pump(root, lambda: False, 0.3)
        assert p.key == (eid, 1) and p.reader is not None and p.pos == pytest.approx(6.0)  # (sigue el de la máquina)
        assert "No se pudo" not in str(p.status.cget("text")) and a.toasts == []
        # vuelve internet: con el próximo aviso «clips» (cualquier clip que llegue) se cambia
        a.o.api.download = real
        a.o.remote_changed({"clips"})
        assert a.abierto(2)
        assert p.pos == pytest.approx(8.0) and a.toasts == ["Llegó el video del grabador (más nítido)"]
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_la_alerta_que_se_mira_recibe_su_clip_aunque_ya_no_este_en_la_lista(tmp_path):
    """Otro usuario la revisó (con «Sin revisar» ya no entra en la lista) justo cuando llegó el clip del grabador:
    se sigue viendo y el video se cambia igual."""
    import os
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 980000 + os.getpid() % 10000)
        p, eid = a.p, a.eid
        a.elegir()
        assert a.abierto(1)
        a.llega_el_del_grabador()
        a.o.load_alerts = lambda *x, **k: None  # (la lista nueva llega después, sin esta alerta)
        a.o.alerts = [a.otra]
        a.o.remote_changed({"alerts", "clips"})
        assert a.abierto(2)
        assert a.gets[-1] == f"/api/events/{eid}"
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_mientras_se_guarda_el_video_con_la_ia_no_se_cambia(tmp_path):
    import os
    tk, root = _tk()
    a = None
    try:
        a = _Alertas(tk, root, tmp_path, 950000 + os.getpid() % 40000)
        p, eid = a.p, a.eid
        a.elegir()
        assert _pump(root, lambda: p.reader is not None)
        guardados: list = []
        # «⬇ Guardar video» con la IA pedido mientras la IA analiza: queda pendiente
        p.pending_save = (str(tmp_path / "salida.mp4"), lambda info: guardados.append(info), lambda why: None)
        a.llega_el_del_grabador()
        a.o._clip_update(dict(a.event))
        assert p.key == (eid, 1) and p.pending_save is not None  # (no se cambió: se perdería lo pedido)
        assert _pump(root, lambda: bool(guardados), 20.0)  # terminó la IA y guardó el video del clip que se veía
        assert (tmp_path / "salida.mp4").stat().st_size > 0
        # la vuelta siguiente del estado (le llegó un clip a cualquier alerta) ya lo cambia
        a.o.remote_changed({"clips"})
        assert a.abierto(2)
        # una respuesta atrasada, con el clip anterior: no se vuelve atrás
        n = len(a.calls)
        a.o._clip_update({**a.event, "clip_url": f"/api/events/{eid}/clip", "clip_source": "buffer", "clip_rev": 1})
        _pump(root, lambda: False, 0.2)
        assert p.key == (eid, 2) and len(a.calls) == n
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()


def test_de_donde_viene_el_video_y_si_puede_cambiar():
    import agent.oficina as of
    from agent.alerta_video import clip_key
    now = datetime(2026, 12, 15, 15, 0, 0, tzinfo=timezone.utc)
    base = {"id": 7, "occurred_at": "2026-12-15T14:58:00Z", "clip_url": "/api/events/7/clip", "clip_source": "buffer",
            "clip_rev": 1}
    cam, sin = {"id": 1, "nvr_clips": True}, {"id": 2, "nvr_clips": False}
    assert of.alert_age_s(base, now) == 120 and of.alert_age_s({"occurred_at": "2026-12-15T14:58:00"}, now) == 120
    assert of.alert_age_s({"occurred_at": "ayer"}, now) is None and of.alert_age_s({}, now) is None
    # recién llegada, con el clip de la máquina: el del grabador puede llegar (si la cámara se lo pide)
    assert of.clip_may_change(base, cam, now) and of.clip_may_change(base, None, now)
    assert not of.clip_may_change(base, sin, now)
    assert of.clip_may_change({**base, "clip_url": None}, sin, now)  # (sin clip todavía: el suyo sí puede llegar)
    assert not of.clip_may_change({**base, "clip_source": "nvr"}, cam, now)  # ya es el del grabador
    assert not of.clip_may_change({**base, "occurred_at": "2026-12-15T14:30:00Z"}, cam, now)  # hace media hora
    assert not of.clip_may_change(None, cam, now) and not of.clip_may_change({"id": 1}, cam, now)
    assert "se cambia solo en unos minutos" in of.clip_note(base, cam, now)
    assert of.clip_note(base, sin, now) == "  ·  Video armado por la máquina."
    assert of.clip_note({**base, "occurred_at": "2026-12-15T14:30:00Z"}, cam, now) == (
        "  ·  Video armado por la máquina.")
    assert of.clip_note({**base, "clip_source": "nvr"}, cam, now) == "  ·  Video del grabador."
    assert of.clip_note({**base, "clip_url": None}, cam, now) == ""
    assert of.clip_note({**base, "clip_source": "prueba"}, cam, now) == ""  # (alarmas, importados: no se dice nada)
    # un archivo por versión del clip (la primera, con el nombre de siempre: vale lo ya bajado por una app anterior)
    assert of.clip_file(base).name == "vigia_clip_7.mp4" and of.clip_file({"id": 7}).name == "vigia_clip_7.mp4"
    assert of.clip_file({**base, "clip_rev": 2}).name == "vigia_clip_7_2.mp4"
    assert clip_key(base) == (7, 1) and clip_key({"id": 7}) == (7, 0) and clip_key(None) == (None, 0)
    assert clip_key({"id": 7, "clip_rev": True}) == (7, 0) and clip_key({"id": 7, "clip_rev": 2.0}) == (7, 2)


def test_la_app_avisa_a_las_pestanas_cuando_llega_un_clip():
    from agent.__main__ import Agent
    seen: list = []
    ag = Agent.__new__(Agent)
    ag._seen, ag.on_remote_change = {}, lambda kinds: seen.append(set(kinds))
    ag._catalog_at, ag._views_stale = 0.0, False
    ag._note_changes({"rev": "3", "alerts_rev": "10.", "clips_rev": "a1"})  # lo primero es la base: no avisa
    ag._note_changes({"rev": "3", "alerts_rev": "10.", "clips_rev": "a1"})
    assert seen == []
    ag._note_changes({"rev": "3", "alerts_rev": "10.", "clips_rev": "b2"})  # a una alerta le llegó un clip
    assert seen == [{"clips"}]
    ag._note_changes({"rev": "3", "alerts_rev": "11.", "clips_rev": "c3"})  # llegó una alerta y un clip
    assert seen[-1] == {"alerts", "clips"}
    ag._note_changes({"rev": "3", "alerts_rev": "11."})  # un servidor de antes (sin `clips_rev`): nada
    assert len(seen) == 2


def test_el_detalle_de_la_camara_dice_cuantas_alertas_llevan_el_video_del_grabador():
    from agent.oficina import nvr_fluid_text
    assert nvr_fluid_text({"nvr_wait": "fluidos 34/40 · 1m 30/40 · 2m 3/9 · 3m 1/6"}) == (
        "Video del grabador (más nítido): 34 de 40 alertas desde que arrancó la máquina (el grabador lo entregó al "
        "pedírselo al minuto, 30 de 40; a los 2 min, 3 de 9; a los 3 min, 1 de 6).")
    assert nvr_fluid_text({"nvr_wait": "fluidos 0/3 · 15s 0/3 · sin pedir 2"}) == (
        "Video del grabador (más nítido): 0 de 3 alertas desde que arrancó la máquina (el grabador lo entregó al "
        "pedírselo a los 15 s, 0 de 3).")
    assert nvr_fluid_text({"nvr_wait": "fluidos 2/2"}).endswith("2 de 2 alertas desde que arrancó la máquina.")
    for nada in (None, {}, {"nvr_wait": ""}, {"nvr_wait": "fluidos 0/0 · sin pedir 1"}, {"nvr_wait": "otra cosa"},
                 {"nvr_wait": "fluidos x/y"}, {"nvr_wait": 7}):
        assert nvr_fluid_text(nada) == ""
    # (21 dic) y cuántos clips armó la máquina con todos los cuadros de la cámara (tests/test_clip_todos_los_cuadros.py)
    from agent.oficina import clip_fluid_text
    assert clip_fluid_text({"clip_fluid": "fluidos 12/14 · sin tramo ×2"}) == (
        "Clips fluidos (con todos los cuadros de la cámara): 12 de 14 alertas desde que arrancó la máquina (los demás "
        "salieron como antes: la máquina no tenía guardado ese rato del video, 2).")
    assert clip_fluid_text({"clip_fluid": "fluidos 3/3"}).endswith("3 de 3 alertas desde que arrancó la máquina.")
    for nada in (None, {}, {"clip_fluid": ""}, {"clip_fluid": "fluidos 0/0"}, {"clip_fluid": "x"}, {"clip_fluid": 7}):
        assert clip_fluid_text(nada) == ""


def test_de_punta_a_punta_la_cola_de_la_maquina_el_servidor_y_la_app(tmp_path):
    """La máquina encola la alerta con su clip y, más tarde, el del grabador; el servidor lo reemplaza y le avisa a la
    app con el estado; la app (pestaña «Alertas») lo baja y la IA lo analiza de nuevo. Todo con el servidor y la cola
    de envío de verdad; lo único de mentira es la IA."""
    import types

    import pytest

    from agent.__main__ import Agent
    from agent.outbox import Outbox, ServerClient
    tk, root = _tk()
    a = None
    try:
        app = _app(tmp_path, None)
        with TestClient(app) as c, TestClient(app) as maquina:
            h, cam, pc = _setup(c)
            assert c.put(f"/api/cameras/{cam['id']}", json={
                "client_id": cam["client_id"], "agent_id": cam["agent_id"], "name": "Salón", "host": "h",
                "mode": "vivo", "nvr_clips": True}).status_code == 200
            # ---- la máquina: la alerta y su clip (el que arma con lo que analizó), por la cola de envío
            ob = Outbox(tmp_path / "outbox", ServerClient("http://testserver", h["X-Agent-Token"], http=maquina))
            uid = "c" * 32
            meta = {"uuid": uid, "camera_id": cam["id"], "type": "mano_bolsillo", "description": "mano al bolsillo #7",
                    "track_id": 7, "video_ts": 0.0, "occurred_at": (NOW - timedelta(minutes=2)).isoformat(),
                    "bbox": [220, 100, 280, 300], "frame_size": [640, 360], "features": {}, "alert": True}
            ob.add_event(cam["id"], meta, JPG)
            del_buffer = _video(ob.clip_path(uid), 10.0, 10)
            ob.clip_done(uid, "buffer", 5.0)
            assert ob.flush_once() == 1 and ob.pending() == 0
            # ---- la app de un operador, con «Alertas» a la vista
            api = types.SimpleNamespace(get=lambda path, **k: c.get(path, params=k or None).json(),
                                        download=lambda url: c.get(url).content)
            alerts = api.get("/api/events")["items"]
            eid = alerts[0]["id"]
            assert alerts[0]["clip_source"] == "buffer" and alerts[0]["clip_rev"] == 1
            a = _Alertas(tk, root, tmp_path, eid, api=api, alerts=alerts, cameras=api.get("/api/cameras"))
            assert a.o.cameras[0]["nvr_clips"] is True
            ag = Agent.__new__(Agent)  # (lo que hace la app con cada respuesta del estado, cada 10 s)
            ag._seen, ag.on_remote_change = {}, a.o.remote_changed
            ag._catalog_at, ag._views_stale = 0.0, False
            ag._note_changes(c.post("/api/agent/status", headers=pc, json={"cameras": []}).json())
            a.elegir()
            assert a.abierto(1)
            p = a.p
            assert p.duration == pytest.approx(10.0, abs=0.3) and p.offset == 5.0 and len(a.calls) == 1
            assert Path(p.path).read_bytes() == del_buffer
            assert "Video armado por la máquina: si el grabador entrega el suyo" in a.texto()
            # ---- minutos después: el grabador entregó su clip y la máquina lo encola para reemplazar al otro
            del_grabador = _video(ob.replacement_path(uid), 12.0, 25)
            ob.replacement_done(uid, "nvr", 7.0)
            assert ob.pending() == 1 and ob.flush_once() == 1 and ob.pending() == 0
            # ---- la vuelta siguiente del estado le avisa a la app: baja el nuevo y lo analiza de nuevo
            ag._note_changes(c.post("/api/agent/status", headers=pc, json={"cameras": []}).json())
            assert a.abierto(2)
            assert p.duration == pytest.approx(12.0, abs=0.3) and p.offset == 7.0 and len(a.calls) == 2
            assert Path(p.path).read_bytes() == del_grabador and p.path.endswith(f"vigia_clip_{eid}_2.mp4")
            assert "Video del grabador." in a.texto()
            assert p.event["clip_url"] == f"/api/events/{eid}/clip?v=2" and p.event["clip_source"] == "nvr"
            # otra vuelta del estado sin cambios: nada
            n = len(a.calls)
            ag._note_changes(c.post("/api/agent/status", headers=pc, json={"cameras": []}).json())
            _pump(root, lambda: False, 0.2)
            assert len(a.calls) == n and p.key == (eid, 2)
    finally:
        if a is not None:
            a.cerrar()
        root.destroy()

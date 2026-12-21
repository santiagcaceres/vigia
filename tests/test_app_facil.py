"""La app más fácil de usar (10 nov, el dueño: «la app de escritorio es poco intuitiva… hacelo lo más fluido para el
usuario: cómo entrenar, cómo poner a analizar; sacar el en vivo y clips de cada cámara»).

- «Clientes»: la cámara tiene dos pasos a la vista («✎ Marcar zonas» y «▶ Empezar a analizar» / «■ Dejar de analizar»);
  una sola columna dice cómo está y el detalle dice qué le falta. Ya no hay «● En vivo» ni «🎞 Clips» por cámara.
- Guardar las zonas de una cámara que no se analiza ofrece empezar a analizarla ahí mismo.
- «En vivo»: sin nada elegido explica qué hacer; «✎ Marcar zonas» de la cámara que se mira.
- «Entrenar IA hurtos»: una frase dice qué sigue (lo demás, en tests/test_entrenar_ia_app.py)."""

import os
import queue
import types

import pytest

import agent.entrenar_ia as ei
import agent.oficina as of


def _oficina(cams, client=None, admin=True, answer=True):
    """Una Oficina sin ventana: lo que necesitan los pasos de la cámara."""
    o = of.Oficina.__new__(of.Oficina)
    o.is_admin = admin
    o.cameras = cams
    o.clients = [client or {"id": 3, "name": "Minas", "plans": ["hurto", "comercio"]}]
    o.said, o.posts = [], []
    o.mb = types.SimpleNamespace(
        showinfo=lambda *a, **k: o.said.append(("info", a[1])), showwarning=lambda *a, **k: o.said.append(("aviso", a[1])),
        showerror=lambda *a, **k: o.said.append(("error", a[1])),
        askyesno=lambda *a, **k: o.said.append(("pregunta", a[1])) or answer)
    o.bg = types.SimpleNamespace(run=lambda fn, done=None, fail=None: done(fn()) if done else fn())
    o.api = types.SimpleNamespace(post=lambda path, body=None: o.posts.append((path, body)) or {"changed": 1})
    o.v = types.SimpleNamespace(root=types.SimpleNamespace(after=lambda ms, fn: fn()))
    o.on_config_saved = lambda: o.posts.append(("config", None))
    o.refresh_all = lambda on_done=None, on_fail=None: on_done() if on_done else None
    o.config_saved = lambda: o.posts.append(("guardado", None))
    o.chosen = list(cams)
    o._sel_cameras = lambda: o.chosen
    o._sel_client = lambda: o.clients[0]
    o._client_of = lambda cam: o.clients[0]
    return o


def _cam(i=1, **kw):
    return {"id": i, "client_id": 3, "name": f"Cámara {i}", "enabled": True, "plans": None, "profile": "general",
            "measures": ["hurto", "comercio"], "zones": [], "analyzed": False, "agent_id": None, "status": None, **kw}


ZONA = [{"name": "Góndola", "type": "shelf", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}]
EN_LINEA = {"agent_online": True, "state": "en_linea", "fps": 5.0}


def test_el_estado_de_la_camara_en_una_frase_y_que_le_falta():
    o = _oficina([])
    # sin analizar: lo dice así (antes eran dos columnas: «—» y «No»)
    c = _cam()
    assert o._cam_state(c) == "No se analiza" and o._zones_text(c) == "Sin marcar"
    assert o._next_step(c, o.clients[0]) == ("Paso 2: «✎ Marcar zonas» (góndolas, caja, salida, entrada). Después, "
                                             "«▶ Empezar a analizar».", False)
    c = _cam(zones=ZONA)
    assert o._zones_text(c) == "✔ 1"
    assert o._next_step(c, o.clients[0])[0].startswith("Paso 3: «▶ Empezar a analizar»")
    # marcada para analizar, sin máquina
    c = _cam(zones=ZONA, analyzed=True)
    assert o._cam_state(c) == "Esperando una máquina de análisis"
    assert "prendé una en la pestaña «Máquinas»" in o._next_step(c, o.clients[0])[0]
    assert "avisale a un administrador" in _oficina([], admin=False)._next_step(c, o.clients[0])[0]
    # en una máquina, andando
    c = _cam(zones=ZONA, analyzed=True, agent_id=7, status={**EN_LINEA, "idle_pct": 40})
    assert o._cam_state(c) == "Analizando · 5 cuadros/s · 40% quieta"
    assert o._next_step(c, o.clients[0]) == ("Lista: se analiza en una máquina y da alertas y métricas.", True)
    # se analiza sin zonas: lo avisa (no es un error: los gestos y el conteo general andan)
    c = _cam(analyzed=True, agent_id=7, status=EN_LINEA)
    step, ready = o._next_step(c, o.clients[0])
    assert not ready and "le faltan las zonas" in step and "«Salida sin pagar»" in step
    c = _cam(analyzed=True, agent_id=7, status=EN_LINEA, measures=["comercio"])
    assert "no cuenta quién entra ni por sector" in o._next_step(c, o.clients[0])[0]
    # un depósito sin zonas vale (toda la imagen es zona restringida)
    c = _cam(analyzed=True, agent_id=7, status=EN_LINEA, profile="deposito")
    assert o._next_step(c, o.clients[0])[1]
    # la máquina se cayó, o no puede abrir el video
    c = _cam(zones=ZONA, analyzed=True, agent_id=7, status={"agent_online": False, "state": "en_linea"})
    assert o._cam_state(c) == "La máquina está desconectada"
    c = _cam(zones=ZONA, analyzed=True, agent_id=7, status={"agent_online": True, "state": "sin_conexion"})
    assert o._cam_state(c) == "Sin conexión" and "«Probar conexión»" in o._next_step(c, o.clients[0])[0]
    assert o._cam_state(_cam(enabled=False)) == "Deshabilitada"
    # recién se dejó de analizar: el último estado que mandó la máquina ya no cuenta
    assert o._cam_state(_cam(zones=ZONA, status=EN_LINEA)) == "No se analiza"


def test_empezar_y_dejar_de_analizar_con_un_boton():
    # con zonas: va directo, sin preguntas
    c = _cam(zones=ZONA)
    o = _oficina([c])
    assert o._analyze_label() == of.ANALYZE_ON == "▶ Empezar a analizar"
    o.set_analyze(None)
    assert o.posts[0] == ("/api/cameras/analyze", {"camera_ids": [1], "analyze": True})
    assert not [m for m in o.said if m[0] == "pregunta"]
    # sin máquina en línea lo dice (no queda «analizando» en silencio)
    assert o.said and o.said[-1][0] == "aviso" and "no hay ninguna máquina de análisis en línea" in o.said[-1][1]
    # sin zonas pregunta, explicando qué se pierde; con «No», nada
    o = _oficina([_cam()], answer=False)
    o.set_analyze(None)
    assert o.posts == [] and "no tiene zonas marcadas" in o.said[-1][1] and "«✎ Marcar zonas»" in o.said[-1][1]
    # la que ya se analiza: el botón cambia y pide confirmar
    c = _cam(zones=ZONA, analyzed=True, agent_id=7, status=EN_LINEA)
    o = _oficina([c])
    assert o._analyze_label() == of.ANALYZE_OFF == "■ Dejar de analizar"
    o.set_analyze(None)
    assert "¿Dejar de analizar «Cámara 1»?" in o.said[0][1]
    assert o.posts[0] == ("/api/cameras/analyze", {"camera_ids": [1], "analyze": False})
    # varias a la vez; si alguna no se analiza, el botón las empieza
    o = _oficina([_cam(1, zones=ZONA), _cam(2, zones=ZONA, analyzed=True, agent_id=7)])
    assert o._analyze_label() == of.ANALYZE_ON
    o.set_analyze(None)
    assert o.posts[0][1] == {"camera_ids": [1, 2], "analyze": True}
    # sin nada elegido, lo dice
    o = _oficina([])
    o.set_analyze(None)
    assert o.posts == [] and "Elegí una cámara" in o.said[-1][1]


def test_al_guardar_las_zonas_ofrece_empezar_a_analizar():
    c = _cam(zones=ZONA)
    o = _oficina([c])
    o.zones_done(c, ZONA)
    assert "¿Empezar a analizarla ahora?" in o.said[0][1]
    assert o.posts[0] == ("/api/cameras/analyze", {"camera_ids": [1], "analyze": True}) and ("guardado", None) in o.posts
    # con «No» queda como estaba
    o = _oficina([c], answer=False)
    o.zones_done(c, ZONA)
    assert o.posts == []
    # la que ya se analiza (o se quedó sin zonas): no hay nada que preguntar
    o = _oficina([c])
    o.zones_done({**c, "analyzed": True}, ZONA)
    o.zones_done(c, [])
    assert o.said == [] and o.posts == []


def test_ya_no_hay_en_vivo_ni_clips_por_camara():
    assert not hasattr(of.Oficina, "clips_dialog") and not hasattr(of.Oficina, "upload_clip")
    o = _oficina([_cam()])
    o.cam_tree = types.SimpleNamespace(selection_set=lambda *a: None, get_children=lambda: ())

    class Menu:
        def __init__(self):
            self.labels = []

        def add_command(self, label=None, command=None):
            self.labels.append(label)

        def add_separator(self):
            pass
    for full in (False, True):
        m = Menu()
        o._fill_camera_menu(m, full=full)
        text = " | ".join(m.labels)
        assert "Clips" not in text and "Subir" not in text and "con la IA" not in text, text
        assert "Ver en la pestaña «En vivo»" in text
        # «Alertas que da…» y «Qué mide…» son botones de la barra: en «Más» no se repiten (con clic derecho, sí)
        assert ("Alertas que da…" in text and "Qué mide…" in text) == full, text
    assert m.labels[:3] == ["✎ Marcar zonas…", "▶ Empezar a analizar", "Editar…"]
    # (un operador no borra cámaras)
    o.is_admin = False
    m = Menu()
    o._fill_camera_menu(m, full=True)
    assert "Eliminar…" not in m.labels
    # «Ver en la pestaña «En vivo»» pasa a esa pestaña con la cámara elegida
    seen = []
    o.v = types.SimpleNamespace(show_camera=lambda cid: seen.append(cid) or True)
    o.watch_live(o.cameras[0])
    assert seen == [1] and o.said == []
    o.v = types.SimpleNamespace(show_camera=lambda cid: False)  # (todavía no llegó la lista de «En vivo»)
    o.watch_live(o.cameras[0])
    assert "Abrí la pestaña «En vivo»" in o.said[-1][1]


def test_marcar_zonas_desde_en_vivo_usa_lo_que_se_esta_viendo(monkeypatch):
    import numpy as np
    c = _cam(7, zones=ZONA, analyzed=True)
    o = _oficina([c])
    o._tune_windows = []
    opened = []
    monkeypatch.setattr(of, "ZonesEditor", lambda app, cam, **kw: opened.append((cam["id"], kw)))
    frame = np.zeros((90, 160, 3), np.uint8)
    o.agent_of = lambda: types.SimpleNamespace(live_frame=lambda cid: frame if cid == 7 else None)
    o.zones_from_live(7)
    cam_id, kw = opened[0]
    assert cam_id == 7 and kw["image"] is frame and "En vivo" in kw["note"]
    assert "ya se analiza" in kw["confirm"]  # (las zonas nuevas rigen enseguida en la máquina: pregunta al guardar)
    # el video todavía no abrió: el editor busca la imagen por su cuenta (la guardada o una foto del vivo)
    o.agent_of = lambda: types.SimpleNamespace(live_frame=lambda cid: None)
    o.zones_from_live(7)
    assert opened[1][1]["image"] is None and opened[1][1]["note"] is None
    # una cámara que todavía no está en la lista de «Clientes»
    o.zones_from_live(99)
    assert len(opened) == 2 and "Todavía no llegó la lista" in o.said[-1][1]


def test_las_etiquetas_dicen_falsa_alarma():
    assert of.LABEL_NAMES["falso_positivo"] == "Falsa alarma"


def test_entrenar_dice_que_sigue():
    base = {"clips": 0, "theft_clips": 0, "marks": 0, "normal_clips": 0, "normal_minutes": 0.0, "unmarked": 0,
            **ei.MIN_KEYS}
    assert ei.guide_text(base, []).startswith("Empezá por «⬆ Subir clips…»")
    c = {**base, "clips": 4, "unmarked": 2}
    assert ei.guide_text(c, []).startswith("Falta decir qué pasa en 2 clips («Sin marcar»)")
    c = {**base, "clips": 4, "theft_clips": 1, "marks": 1, "normal_clips": 3}
    assert ei.guide_text(c, []).startswith("Faltan datos: al menos 5 hurtos marcados")
    c = {**base, "clips": 9, "theft_clips": 3, "marks": 6, "normal_clips": 3}
    assert ei.guide_text(c, []) == "Ya alcanza para una primera prueba: apretá «Entrenar» (abajo a la izquierda)."
    assert "apagada" in ei.guide_text(c, [{"id": 1, "active": False}])
    assert ei.guide_text(c, [{"id": 1, "active": False}, {"id": 2, "active": True}]).startswith(
        "La IA de movimientos está activada")
    # lo que falta marcar va antes que todo (aunque ya haya una IA activa)
    assert ei.guide_text({**c, "unmarked": 1}, [{"id": 2, "active": True}]).startswith("Falta decir qué pasa en 1 clip ")


# ---------------------------------------------------------------- con ventana
def _tk():
    tk = pytest.importorskip("tkinter")
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla (correr con xvfb-run)")
    return tk


def test_en_vivo_explica_que_hacer_y_tiene_marcar_zonas(tmp_path):
    _tk()
    from agent import ventana as vm
    v = vm.Ventana(tmp_path / "ventana.json")
    if not v.open:
        pytest.skip("sin Tk")
    try:
        said, asked = [], []
        v.messagebox = types.SimpleNamespace(showinfo=lambda *a, **k: said.append(a[1]), askyesno=lambda *a, **k: True)
        v.build_main("admin (administrador)", analyze=True, on_demand=True)
        v.on_zones = asked.append
        v.set_cameras([(1, "Minas", "Entrada", ""), (2, "Minas", "Caja", "Se analiza")])
        v.root.update()
        # nada elegido: el lugar del video dice qué hacer, con tildes (antes iba dibujado en la imagen, sin ellas)
        v.refresh([], "")
        assert "Elegí a la izquierda las cámaras" in v.canvas.cget("text")
        assert "«▶ Empezar a analizar»" in v.canvas.cget("text")
        # «✎ Marcar zonas» pide una sola cámara
        btn = next(w for w in _walk(v.root) if w.winfo_class() == "TButton" and w.cget("text") == "✎ Marcar zonas")
        btn.invoke()
        assert asked == [] and "una sola cámara" in said[-1]
        # desde «Clientes»: «Ver en la pestaña «En vivo»» la deja elegida y a la vista
        assert v.show_camera(2) and v.selected_ids() == {2}
        assert v.notebook.select() == str(v.live_tab)
        btn.invoke()
        assert asked == [2]
        assert not v.show_camera(99)  # (una que no está en la lista)
        # con una cámara elegida ya no está el texto
        import numpy as np
        v.refresh([("Caja", np.zeros((90, 160, 3), np.uint8), "")], "")
        assert v.canvas.cget("text") == ""
    finally:
        v.close()


def _walk(w):
    yield w
    for c in w.winfo_children():
        yield from _walk(c)


def test_la_pestana_clientes_entra_y_muestra_los_pasos(tmp_path):
    tk = _tk()
    from tkinter import ttk

    from agent import estilo
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"sin Tk: {exc}")
    try:
        root.geometry("1366x698+0+0")
        estilo.aplicar(root)
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True, padx=8, pady=6)
        client = {"id": 3, "name": "Minas", "plans": ["hurto", "comercio"], "hours": {"lun": "09:00-17:00"}}
        solo = {"id": 4, "name": "Kiosco", "plans": ["comercio"]}
        cams = [_cam(1, name="Entrada", zones=ZONA),
                _cam(2, name="Caja", zones=ZONA, analyzed=True, agent_id=7, analyzer_name="maquina-1", status=EN_LINEA,
                     rules_default=["salida_sin_pago", "zona_restringida"], gestures_default=["mano_bolsillo"]),
                _cam(3, name="Mostrador", client_id=4, measures=["comercio"])]
        o = of.Oficina.__new__(of.Oficina)
        o.tk, o.ttk, o.notebook, o.is_admin = tk, ttk, nb, True
        o.v = types.SimpleNamespace(root=root, log_handler=types.SimpleNamespace(q=queue.Queue()))
        o.mb = types.SimpleNamespace(showinfo=lambda *a, **k: None, askyesno=lambda *a, **k: False)
        o.bg = types.SimpleNamespace(run=lambda fn, done=None, fail=None: None)
        o.api = types.SimpleNamespace()
        o.clients, o.cameras, o.alert_counts = [client, solo], cams, {}
        o._tune_windows, o.agent_of = [], None
        o.tab_clients = ttk.Frame(nb, padding=8)
        nb.add(o.tab_clients, text="  Clientes  ")
        o._clip_frame = lambda cam: None
        o.load_alerts = o.refresh_all = lambda *a, **k: None  # (al cambiar de pestaña se pide lo último)
        o._build_clients()
        o._fill_clients()
        root.update()
        # entra en una pantalla de 1366x768
        assert o.tab_clients.winfo_reqwidth() <= o.tab_clients.winfo_width()
        assert o.tab_clients.winfo_reqheight() <= o.tab_clients.winfo_height()
        texts = [str(w.cget("text")) for w in _walk(o.tab_clients) if w.winfo_class() in ("TButton", "TMenubutton")]
        assert "✎ Marcar zonas" in texts and of.ANALYZE_ON in texts
        assert not any("Clips" in t or t == "● En vivo" for t in texts), texts
        assert any(str(w.cget("text")) == of.CAMERA_STEPS for w in _walk(o.tab_clients) if w.winfo_class() == "TLabel")
        # qué mide y de qué avisa cada cámara, siempre a la vista (11 nov: «no tengo la opción para saber qué se mide,
        # qué alertas salen»), con sus botones en la barra (no escondidos en «Más»)
        assert "Alertas que da…" in texts and "Qué mide…" in texts
        assert o.cam_tree.cget("columns") == ("nombre", "estado", "zonas", "mide", "avisa", "alertas")
        assert o.cam_tree.cget("displaycolumns") in (("#all",), "#all")
        row = o.cam_tree.item("2")["values"]
        # (solo tiene una góndola: «salida sin pagar» y «zona restringida» no pueden saltar; los gestos sí)
        assert row[:5] == ["Caja", "Analizando · 5 cuadros/s", "✔ 1", "Hurto · Comercio", "Gestos (bolsillo)"]
        assert o.cam_tree.item("1")["values"][1] == "No se analiza"
        assert o.cam_tree.item("1")["values"][4] == "Nada por ahora (ver abajo)"
        # el botón dice lo que va a hacer con la elegida, y el detalle qué le falta
        o.cam_tree.selection_set("1")
        root.update()
        assert o.an_btn.cget("text") == of.ANALYZE_ON and str(o.an_btn.cget("style")) == "Primario.TButton"
        info = o.cam_info.get("1.0", "end")
        assert info.startswith("Entrada\nPaso 3: «▶ Empezar a analizar»") and "Zonas: Góndola (Góndola)" in info
        o.cam_tree.selection_set("2")
        root.update()
        assert o.an_btn.cget("text") == of.ANALYZE_OFF and str(o.an_btn.cget("style")) == "TButton"
        info = o.cam_info.get("1.0", "end")
        assert info.startswith("Caja\nLista: se analiza en una máquina")
        assert "Estado: Analizando · 5 cuadros/s · en maquina-1" in info
        assert "Mide: Detección de hurtos, Métricas de comercio (como el cliente)" in info
        assert "Avisa de: Gestos (bolsillo)" in info
        assert ("No avisa: salida sin pagar (falta marcar «Salida»); zona restringida (falta marcar una zona "
                "«Restringida»)") in info
        o.cl_tree.selection_set("4")
        root.update()
        assert o.cam_tree.item("3")["values"][3:5] == ["Comercio", "Nada (solo cuenta)"]
        assert "ninguna se analiza todavía" in o.cam_title.cget("text")
        # (19 dic) la cabecera dice si el reporte de métricas ya se le puede mandar al cliente: a Minas le falta la
        # línea de entrada en la cámara que se analiza
        o.cl_tree.selection_set("3")
        root.update()
        assert "Reporte: ⚠ todavía no se le puede mandar al cliente" in o.cl_report.cget("text")
        assert "Falta marcar la entrada" in o.cl_report.cget("text") and str(o.cl_report.cget("style")) == "Aviso.TLabel"
        cams[1]["zones"] = [{"name": "Puerta", "type": "entrance", "line": True, "polygon": [[0.2, 0.5], [0.8, 0.5]]},
                            {"name": "Mostrador", "type": "staff", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}]
        o._fill_cameras()
        assert o.cl_report.cget("text") == "Reporte: ✔ listo para mandarle al cliente"
        assert str(o.cl_report.cget("style")) == "Suave.TLabel"
        client["plans"] = ["hurto"]  # un cliente de solo hurtos no tiene reporte de métricas: no dice nada
        o._fill_cameras()
        assert o.cl_report.cget("text") == ""
    finally:
        root.destroy()



def test_de_que_avisa_cada_camara_y_por_que_no():
    """«Avisa de» dice lo que de verdad puede saltar (11 nov, el dueño: «¿dónde está lo que avisa cuando ve a alguien
    fuera de hora? ¿cómo lo desactivo?»): «fuera de horario» solo si el cliente tiene horario y la cámara sigue
    mirando con el local cerrado (si no, el servidor ni la manda); las reglas de zonas, solo con sus zonas."""
    zonas = [{"name": "Góndola", "type": "shelf"}, {"name": "Puerta", "type": "exit"}]
    abierto = {"id": 3, "plans": ["hurto"], "hours": {"lun": "09:00-17:00"}}
    cam = _cam(zones=zonas, rules={"enabled_rules": ["salida_sin_pago", "fuera_de_horario"]}, gestures={"enabled": []})
    assert of.warns_text(cam, abierto) == "Salida sin pagar"
    on, off = of.camera_warns(cam, abierto)
    assert on == ["Salida sin pagar"] and off[0][0] == "Fuera de horario" and "no mira" in off[0][1]
    assert of.warns_text({**cam, "off_hours": "vivo"}, abierto) == "Salida sin pagar, Fuera de horario"
    assert "no tiene horario" in of.rule_blocked("fuera_de_horario", {**cam, "off_hours": "vivo"}, {"plans": ["hurto"]})
    assert "Hik-Connect" in of.rule_blocked("fuera_de_horario", {**cam, "off_hours": "alarmas", "brand": "hikconnect"},
                                            abierto)
    # depósito: toda la imagen es restringida aunque no tenga zonas
    assert of.rule_blocked("zona_restringida", _cam(profile="deposito"), abierto) == ""
    assert "«Góndola» y «Salida»" in of.rule_blocked("salida_sin_pago", _cam(), abierto)
    # los gestos que quedan (bolsillo y ropa: «mano en la bolsa» se sacó el 30 nov) van como «Gestos» en la lista (en
    # el detalle, con los nombres); el servidor ya no manda «mano_bolsa» en los del tipo
    from core.gestos import ACTIVE_GESTURES, MANO_BOLSA
    assert MANO_BOLSA not in ACTIVE_GESTURES and len(ACTIVE_GESTURES) == 2
    todos = _cam(zones=ZONA, rules={"enabled_rules": []}, gestures=None, gestures_default=list(ACTIVE_GESTURES))
    assert of.warns_text(todos, abierto) == "Gestos"
    assert of.camera_warns(todos, abierto)[0] == ["Gestos (bolsillo, ropa)"]
    # uno solo no es «todos»: va con su nombre también en la lista
    assert of.warns_text(_cam(zones=ZONA, rules={"enabled_rules": []}, gestures={"enabled": ["mano_ropa"]}),
                         abierto) == "Gestos (ropa)"
    # (21 dic, el dueño: «que solo avisen si está dentro de la zona») sin una zona «Góndola» los gestos no pueden
    # saltar: no figuran en «Avisa de» y el detalle dice qué falta
    sin_gondola = {**todos, "zones": [{"name": "Caja", "type": "checkout"}]}
    assert of.warns_text(sin_gondola, abierto) == "Nada por ahora (ver abajo)"
    on, off = of.camera_warns(sin_gondola, abierto)
    assert on == [] and off[0][0] == "Gestos (bolsillo, ropa)" and "falta marcar una zona «Góndola»" in off[0][1]
    assert of.rule_blocked(of.GESTURES_RULE, todos, abierto) == ""
    assert "Hoy no puede saltar" in of.blocked_note(of.GESTURES_RULE, [sin_gondola], abierto)
    assert of.blocked_note(of.GESTURES_RULE, [todos], abierto) == ""
    assert of.warns_text(_cam(rules={"enabled_rules": []}), abierto) == "Nada (solo cuenta)"
    assert of.warns_text(_cam(measures=["comercio"]), abierto) == "Nada (solo cuenta)"
    assert of.warns_text(_cam(measures=[]), abierto) == "—"
    # en «Alertas que da…»: por qué no puede saltar en estas cámaras
    dos = [{**cam, "name": "A"}, {**cam, "name": "B", "off_hours": "vivo"}]
    assert of.blocked_note("fuera_de_horario", dos, abierto).startswith("Hoy no puede saltar en 1 de las 2 (A)")
    assert of.blocked_note("fuera_de_horario", dos[:1], abierto).startswith("Hoy no puede saltar: con el local")
    assert of.blocked_note("salida_sin_pago", dos, abierto) == ""


def test_usuarios_a_todo_el_alto_con_filtro_y_clave_nueva():
    """Administración → Usuarios (11 nov, el dueño: «que ocupe todo el largo de la pantalla y filtrá por clientes,
    operadores… y mostrá la contraseña de todos al darle editar»): la lista llena el alto y se filtra por rol. Las claves
    no se pueden mostrar (el servidor guarda solo su huella): en «Editar», «Generar» da una nueva, se ve en claro y al
    guardar sale con «Copiar» para pasarla."""
    tk = pytest.importorskip("tkinter")
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla (correr con xvfb-run)")
    from tkinter import ttk

    from agent import estilo
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"sin Tk: {exc}")
    try:
        root.geometry("1366x698+0+0")
        estilo.aplicar(root)
        users = [{"id": 1, "username": "admin", "role": "admin", "active": True},
                 {"id": 2, "username": "lucia", "role": "entrenador", "active": True},
                 {"id": 3, "username": "minas", "role": "cliente", "client_id": 3, "active": True},
                 {"id": 4, "username": "cristino", "role": "cliente", "client_id": 4, "active": True}]
        o = of.Oficina.__new__(of.Oficina)
        o.tk, o.ttk, o.is_admin = tk, ttk, True
        o.v = types.SimpleNamespace(root=root, log_handler=types.SimpleNamespace(q=queue.Queue()))
        o.clients = [{"id": 3, "name": "Minas"}, {"id": 4, "name": "Cristino"}]
        o.cameras = []
        sent, said = [], []
        o.mb = types.SimpleNamespace(showinfo=lambda *a, **k: None, showerror=lambda *a, **k: said.append(a[1]))
        o.bg = types.SimpleNamespace(run=lambda fn, done=None, fail=None: done(fn()) if done else fn())
        o.api = types.SimpleNamespace(get=lambda path, **kw: users, server="https://analitica-critica.vercel.app",
                                      put=lambda path, body: sent.append((path, body)) or body)
        o.config_saved = lambda: None
        o.tab_admin = ttk.Frame(root, padding=8)
        o.tab_admin.pack(fill="both", expand=True)
        o._build_admin()
        o.load_users()
        root.update()
        # la lista llena el alto que sobra
        assert o.us_tree.winfo_height() > 400, o.us_tree.winfo_height()
        assert [o.us_tree.item(i)["text"] for i in o.us_tree.get_children()] == ["admin", "lucia", "cristino", "minas"]
        assert str(o.us_filter_btns["cliente"].cget("text")) == "Clientes (2)"
        o.us_filter.set("cliente")
        o._fill_users()
        assert [o.us_tree.item(i)["text"] for i in o.us_tree.get_children()] == ["cristino", "minas"]
        o.us_filter.set("entrenador")
        o._fill_users()
        assert [o.us_tree.item(i)["text"] for i in o.us_tree.get_children()] == ["lucia"]

        # «Editar»: la clave no se ve (no se guarda); «Generar» da una nueva, en claro, y al guardar sale con «Copiar»
        o.user_dialog(users[1])
        root.update()
        top = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)][-1]
        labels = [str(w.cget("text")) for w in _walk(top) if w.winfo_class() == "TLabel"]
        assert of.PASSWORD_NOTE in labels
        entry = next(w for w in _walk(top) if w.winfo_class() == "TEntry" and str(w.cget("show")) == "•")
        next(w for w in _walk(top) if w.winfo_class() == "TButton" and str(w.cget("text")) == "Generar").invoke()
        new = entry.get()
        assert len(new) >= 10 and str(entry.cget("show")) == ""
        next(w for w in _walk(top) if w.winfo_class() == "TButton" and str(w.cget("text")) == "Guardar").invoke()
        root.update()
        assert sent and sent[-1][0] == "/api/users/2" and sent[-1][1]["password"] == new, said
        shown = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel) and w.winfo_exists()][-1]
        text = next(w for w in _walk(shown) if w.winfo_class() == "Text").get("1.0", "end")
        assert "Usuario: lucia" in text and f"Clave: {new}" in text
        next(w for w in _walk(shown) if w.winfo_class() == "TButton" and str(w.cget("text")) == "Copiar").invoke()
        assert root.clipboard_get() == text.rstrip("\n")
    finally:
        root.destroy()

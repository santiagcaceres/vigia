"""Actualización de la app de escritorio: versiones, descarga desde el servidor y reemplazo del .exe."""

import io
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient

from agent import actualizar
from server.main import Settings, create_app

ADMIN = ("admin", "clave-admin-123")


def test_comparar_versiones():
    assert actualizar.is_newer("1.8.0", "1.7.0")
    assert actualizar.is_newer("1.10.0", "1.9.3")
    assert not actualizar.is_newer("1.7.0", "1.7.0")
    assert not actualizar.is_newer("1.6.9", "1.7.0")
    assert actualizar.is_newer("1.7.0", "dev")  # una copia de desarrollo siempre puede actualizar
    assert actualizar.is_newer("1.7.0", "dev-12")
    assert not actualizar.is_newer(None, "1.0.0") and not actualizar.is_newer("", "1.0.0")


def _zip_with_exe(size: int = 1_200_000) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("VigiaAgente.exe", b"MZ" + b"\0" * size)
        z.writestr("LEEME.txt", "hola")
    return buf.getvalue()


def test_sacar_y_reemplazar_exe(tmp_path):
    zp = tmp_path / "a.zip"
    zp.write_bytes(_zip_with_exe())
    exe = tmp_path / "VigiaAgente.exe"
    exe.write_bytes(b"viejo")
    new = actualizar.extract_exe(zp, tmp_path / "VigiaAgente.nuevo.exe")
    actualizar.swap_exe(new, exe)
    assert exe.read_bytes().startswith(b"MZ") and (tmp_path / "VigiaAgente.viejo.exe").read_bytes() == b"viejo"
    # un .zip sin el programa, o incompleto, no toca nada
    bad = tmp_path / "b.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("otra.txt", "x")
    with pytest.raises(ValueError):
        actualizar.extract_exe(bad, tmp_path / "x.exe")
    small = tmp_path / "c.zip"
    small.write_bytes(_zip_with_exe(10))
    with pytest.raises(ValueError):
        actualizar.extract_exe(small, tmp_path / "y.exe")


def test_el_programa_pasa_a_llamarse_analitica_critica(tmp_path, monkeypatch):
    """1.22: VigiaAgente.exe deja una copia «Analítica Crítica.exe» y la abre; la copia borra el viejo. No se renombra
    en el lugar: el .exe de un solo archivo lee sus módulos de su propio archivo mientras corre (en la 1.22.0 se caía).
    Las actualizaciones siguientes reemplazan el archivo nuevo, vengan con el nombre viejo o el nuevo en el .zip."""
    exe = tmp_path / "VigiaAgente.exe"
    exe.write_bytes(b"MZ actual")
    (tmp_path / "VigiaAgente.viejo.exe").write_bytes(b"de la actualizacion anterior")
    monkeypatch.setattr(actualizar.sys, "executable", str(exe))
    monkeypatch.setattr(actualizar, "can_self_update", lambda: True)
    monkeypatch.setattr(actualizar.sys, "frozen", True, raising=False)
    monkeypatch.setattr(actualizar.time, "sleep", lambda s: None)
    new = actualizar.adopt_name()
    assert new == tmp_path / "Analítica Crítica.exe" and new.read_bytes() == b"MZ actual"
    assert exe.exists()  # el que corre sigue en su lugar hasta cerrarse
    assert not (tmp_path / "Analítica Crítica.copiando.exe").exists()
    # se abre la copia: con el nombre nuevo no se copia otra vez y borra el viejo y lo de la actualización anterior
    monkeypatch.setattr(actualizar.sys, "executable", str(new))
    assert actualizar.adopt_name() is None
    actualizar.cleanup_old()
    assert not exe.exists() and not (tmp_path / "VigiaAgente.viejo.exe").exists() and new.exists()
    # actualización siguiente: el .zip trae VigiaAgente.exe (para las versiones viejas) y queda con el nombre nuevo
    zp = tmp_path / "a.zip"
    zp.write_bytes(_zip_with_exe())
    nuevo = actualizar.extract_exe(zp, new.with_name(new.stem + ".nuevo.exe"))
    actualizar.swap_exe(nuevo, new)
    assert new.read_bytes().startswith(b"MZ\0") and (tmp_path / "Analítica Crítica.viejo.exe").read_bytes() == b"MZ actual"
    # si ya había un archivo con el nombre nuevo, no se copia nada
    other = tmp_path / "otra"
    other.mkdir()
    (other / "VigiaAgente.exe").write_bytes(b"MZ")
    (other / "Analítica Crítica.exe").write_bytes(b"MZ otro")
    monkeypatch.setattr(actualizar.sys, "executable", str(other / "VigiaAgente.exe"))
    assert actualizar.adopt_name() is None and (other / "Analítica Crítica.exe").read_bytes() == b"MZ otro"


@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False, github_token="tok-de-prueba"))


def test_ultima_version_y_link_de_descarga(app, monkeypatch):
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path.endswith("/releases/latest"):
            return httpx.Response(200, json={"tag_name": "agente-v1.8.0", "published_at": "2026-10-23T10:00:00Z",
                                             "body": "notas", "assets": [{"id": 77, "name": "VigiaAgente-windows.zip",
                                                                          "size": 90_000_000}]})
        if req.url.path.endswith("/releases/assets/77"):
            return httpx.Response(302, headers={"location": "https://objects.example/firmado.zip"})
        return httpx.Response(404)

    real = httpx.Client
    monkeypatch.setattr("server.main.httpx.Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    with TestClient(app) as c:
        assert c.get("/api/app/update").status_code == 401
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        info = c.get("/api/app/update").json()
        assert info["version"] == "1.8.0" and info["url"] is None and info["size"] == 90_000_000
        info = c.get("/api/app/update", params={"download": 1}).json()
        assert info["url"] == "https://objects.example/firmado.zip"
        assert seen[0].headers["authorization"] == "Bearer tok-de-prueba"
        r = c.get("/api/app/download", follow_redirects=False)
        assert r.status_code == 302 and r.headers["location"] == "https://objects.example/firmado.zip"
        # un cliente no puede pedirla
        cid = c.post("/api/clients", json={"name": "X", "web_username": "dueno-x", "web_password": "clave-larga-1"}).json()["id"]
        u = TestClient(app)
        u.post("/api/login", json={"username": "dueno-x", "password": "clave-larga-1"})
        assert cid and u.get("/api/app/update").status_code == 403


def test_la_mac_pide_su_zip(app, monkeypatch):
    """2 dic: la app de Mac pide `plataforma=mac` y recibe el .zip de Mac de la misma versión; si esa versión salió solo
    para Windows, para la Mac no hay nada nuevo. Sin `plataforma` (las apps de Windows de siempre), el de Windows."""
    assets = [{"id": 77, "name": "AnaliticaCritica-windows.zip", "size": 90_000_000},
              {"id": 78, "name": "AnaliticaCritica-mac.zip", "size": 120_000_000}]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/releases/latest"):
            return httpx.Response(200, json={"tag_name": "agente-v1.55.0", "assets": assets})
        if req.url.path.endswith("/releases/assets/77"):
            return httpx.Response(302, headers={"location": "https://objects.example/windows.zip"})
        if req.url.path.endswith("/releases/assets/78"):
            return httpx.Response(302, headers={"location": "https://objects.example/mac.zip"})
        return httpx.Response(404)

    real = httpx.Client
    monkeypatch.setattr("server.main.httpx.Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        info = c.get("/api/app/update", params={"plataforma": "mac"}).json()
        assert info["version"] == "1.55.0" and info["size"] == 120_000_000
        assert c.get("/api/app/update", params={"plataforma": "mac", "download": 1}).json()["url"].endswith("mac.zip")
        assert c.get("/api/app/update", params={"download": 1}).json()["url"].endswith("windows.zip")
        r = c.get("/api/app/download", params={"plataforma": "mac"}, follow_redirects=False)
        assert r.status_code == 302 and r.headers["location"].endswith("mac.zip")
        assert c.get("/api/app/update", params={"plataforma": "linux"}).status_code == 422
    # una versión que salió solo para Windows: para la Mac no hay nada nuevo (y no se puede bajar)
    assets.pop()
    app2 = create_app(app.state.settings)
    monkeypatch.setattr("server.main.httpx.Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    with TestClient(app2) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        assert c.get("/api/app/update", params={"plataforma": "mac"}).json()["version"] is None
        assert c.get("/api/app/update").json()["version"] == "1.55.0"
        assert c.get("/api/app/update", params={"plataforma": "mac", "download": 1}).status_code == 404


def test_pagina_publica_de_descarga(tmp_path, db_url, monkeypatch):
    """30 dic: /descargar baja la última versión sin usuario. Si GitHub no contesta, la página anda igual."""
    app = create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1], serve_public=True,
                              github_token=""))
    assets = [{"id": 77, "name": "AnaliticaCritica-windows.zip", "size": 90_000_000},
              {"id": 78, "name": "AnaliticaCritica-mac.zip", "size": 120_000_000}]
    calls, down = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if down:
            return httpx.Response(403, headers={"x-ratelimit-remaining": "0"})
        if req.url.path.endswith("/releases/latest"):
            return httpx.Response(200, json={"tag_name": "agente-v1.65.1", "published_at": "2026-12-26T10:00:00Z",
                                             "body": "notas internas", "assets": assets})
        return httpx.Response(302, headers={"location": "https://objects.example/" + req.url.path.rsplit("/", 1)[1]})

    real = httpx.Client
    monkeypatch.setattr("server.main.httpx.Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    with TestClient(app) as c:
        page = c.get("/descargar/")
        assert page.status_code == 200 and "/api/app/latest/windows" in page.text and "/api/app/latest/mac" in page.text
        assert "<script>" not in page.text and c.get("/descargar/descargar.js").status_code == 200  # (la CSP no deja en línea)
        info = c.get("/api/app/latest")
        # solo lo que muestra la página (ni las notas ni el repositorio), y la red de Vercel la guarda un rato
        assert info.json() == {"version": "1.65.1", "published_at": "2026-12-26T10:00:00Z", "windows": 90_000_000,
                               "mac": 120_000_000}
        assert "s-maxage=300" in info.headers["cache-control"]
        for _ in range(5):
            for k, asset in (("windows", "77"), ("mac", "78")):
                r = c.get(f"/api/app/latest/{k}", follow_redirects=False)
                assert r.status_code == 302 and r.headers["location"] == "https://objects.example/" + asset
        assert len(calls) == 3  # (muchas descargas juntas no gastan las consultas a GitHub)
        assert c.get("/api/app/latest/linux").status_code == 422
        # lo de la app sigue pidiendo usuario
        assert c.get("/api/app/update").status_code == 401 and c.get("/api/app/download").status_code == 401
    app2 = create_app(app.state.settings)
    down.append(1)
    with TestClient(app2) as c:
        assert c.get("/api/app/latest").json() == {"version": None}
        assert c.get("/api/app/latest/windows", follow_redirects=False).status_code == 503
        down.clear()
        assets.pop()  # una versión que salió solo para Windows
        assert c.get("/api/app/latest").json()["mac"] is None
        assert c.get("/api/app/latest/mac", follow_redirects=False).status_code == 404


def _mac_app(folder, name="Analítica Crítica.app", tag=b"vieja"):
    exe = folder / name / "Contents" / "MacOS" / "AnaliticaCritica"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(tag)
    (folder / name / "Contents" / "Info.plist").write_text("<plist/>")
    return folder / name, exe


def test_actualizar_la_app_de_mac(tmp_path, monkeypatch):
    """Mac: la app es una carpeta «….app». Se baja el .zip, se saca con ditto, la que corre pasa a «….viejo.app» y la
    nueva toma su lugar (y la vieja se borra al abrir la nueva). Desde un lugar de solo lectura (abierta desde Descargas,
    «App Translocation»), avisa que la muevan a Aplicaciones."""
    apps = tmp_path / "Applications"
    apps.mkdir()
    bundle, exe = _mac_app(apps)
    monkeypatch.setattr(actualizar.sys, "platform", "darwin")
    monkeypatch.setattr(actualizar.sys, "frozen", True, raising=False)
    monkeypatch.setattr(actualizar.sys, "executable", str(exe))
    assert actualizar.app_bundle() == bundle and actualizar.can_self_update()
    assert actualizar.update_query() == {"plataforma": "mac"} and "Mac" in actualizar.manual_hint()
    # el .zip de la versión nueva (como lo arma el workflow: la app adentro, con su nombre)
    src = tmp_path / "armado"
    src.mkdir()
    _mac_app(src, tag=b"nueva")
    zp = tmp_path / "AnaliticaCritica-mac.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in src.rglob("*"):
            z.write(f, f.relative_to(src))

    def fake_download(url, dest, progress=None, verify=True):
        dest.write_bytes(zp.read_bytes())
        return dest

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0] == "ditto":  # (en Linux no hay ditto: se descomprime igual)
            with zipfile.ZipFile(cmd[3]) as z:
                z.extractall(cmd[4])
        return actualizar.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(actualizar, "download", fake_download)
    monkeypatch.setattr(actualizar.subprocess, "run", fake_run)
    assert actualizar.install("https://x/mac.zip") == bundle
    assert exe.read_bytes() == b"nueva" and calls == ["ditto", "xattr"]
    old = apps / "Analítica Crítica.viejo.app"
    assert (old / "Contents" / "MacOS" / "AnaliticaCritica").read_bytes() == b"vieja"
    assert not (apps / ".analitica-actualizacion").exists()
    # al abrir la nueva, se borra la vieja
    monkeypatch.setattr(actualizar.time, "sleep", lambda s: None)
    actualizar.cleanup_old()
    assert not old.exists() and bundle.exists()
    # un .zip sin la app no toca nada
    bad = tmp_path / "malo.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("LEEME.txt", "x")
    monkeypatch.setattr(actualizar, "download", lambda url, dest, *a, **k: dest.write_bytes(bad.read_bytes()) and dest)
    with pytest.raises(ValueError):
        actualizar.install("https://x/mac.zip")
    assert exe.read_bytes() == b"nueva" and not old.exists()
    # abierta desde Descargas sin moverla: macOS la corre desde un lugar de solo lectura
    trans = tmp_path / "private" / "var" / "AppTranslocation" / "X" / "d"
    trans.mkdir(parents=True)
    _, exe2 = _mac_app(trans)
    monkeypatch.setattr(actualizar.sys, "executable", str(exe2))
    with pytest.raises(RuntimeError, match="Aplicaciones"):
        actualizar.install("https://x/mac.zip")


def test_en_mac_la_configuracion_va_en_application_support(tmp_path, monkeypatch):
    """La .app no se puede escribir y se reemplaza entera al actualizarse: agente.env y agent_data van en
    ~/Library/Application Support/Analítica Crítica. En Windows y con Python, junto al programa, como siempre."""
    import agent.__main__ as m

    monkeypatch.setattr(m.sys, "platform", "darwin")
    monkeypatch.setattr(m.sys, "frozen", True, raising=False)
    monkeypatch.setattr(m.Path, "home", classmethod(lambda cls: tmp_path))
    home = m.home_dir()
    assert home == tmp_path / "Library" / "Application Support" / "Analítica Crítica" and home.is_dir()
    monkeypatch.setattr(m.sys, "platform", "win32")
    monkeypatch.setattr(m.sys, "executable", str(tmp_path / "x" / "VigiaAgente.exe"))
    assert m.home_dir() == tmp_path / "x"

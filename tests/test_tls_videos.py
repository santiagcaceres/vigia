"""Videos por https (2 dic): el OpenCV de noviembre (FFmpeg 8) verifica los certificados y su OpenSSL no encuentra los del
sistema; el vivo de Hik-Connect (HLS/FLV) fallaba con «certificate verify failed». `agent.tls_certs` le dice dónde
están (`SSL_CERT_FILE`)."""

import datetime as dt
import http.server
import os
import shutil
import ssl
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import agent


def test_usa_los_certificados_del_sistema_o_los_de_certifi(monkeypatch, tmp_path):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    sistema = tmp_path / "ca.crt"
    sistema.write_text("x")
    real = os.path.isfile
    monkeypatch.setattr(agent.os.path, "isfile", lambda p: p == "/etc/ssl/certs/ca-certificates.crt" or real(p))
    assert agent.tls_certs() == "/etc/ssl/certs/ca-certificates.crt" == os.environ["SSL_CERT_FILE"]
    # sin los del sistema: los de certifi
    monkeypatch.delenv("SSL_CERT_FILE")
    monkeypatch.setattr(agent.os.path, "isfile", lambda p: not p.startswith("/etc/") and real(p))
    import certifi

    assert agent.tls_certs() == certifi.where()
    # si ya estaba fijado, no se toca
    monkeypatch.setenv("SSL_CERT_FILE", str(sistema))
    assert agent.tls_certs() == str(sistema)


def test_al_importar_el_agente_queda_fijado():
    env = {k: v for k, v in os.environ.items() if k != "SSL_CERT_FILE"}
    out = subprocess.run([sys.executable, "-c", "import os, agent; print(os.environ.get('SSL_CERT_FILE') or '')"],
                         env=env, capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parents[1])
    path = out.stdout.strip()
    assert path and Path(path).is_file()


def _cert(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = dt.datetime.now(dt.timezone.utc)
    import ipaddress

    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
            .sign(key, hashes.SHA256()))
    c, k = tmp_path / "cert.pem", tmp_path / "key.pem"
    c.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    k.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    return c, k


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg para armar el HLS")
def test_un_hls_por_https_abre_con_los_certificados(tmp_path):
    """Un HLS por https con un certificado propio: OpenCV lo abre si SSL_CERT_FILE tiene ese certificado (lo que hace
    `tls_certs` con los del sistema para Hik-Connect)."""
    www = tmp_path / "www"
    www.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "4",
                    "-c:v", "libx264", "-f", "hls", "-hls_time", "2", "-hls_list_size", "0", str(www / "v.m3u8")],
                   check=True)
    cert, key = _cert(tmp_path)

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(www), **kw)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    code = ("import cv2, sys; c = cv2.VideoCapture(sys.argv[1], cv2.CAP_FFMPEG); "
            "ok = c.isOpened() and c.read()[0]; print('lee' if ok else 'no')")
    url = f"https://127.0.0.1:{srv.server_address[1]}/v.m3u8"
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("https_proxy", "http_proxy", "all_proxy")}
    try:
        env["SSL_CERT_FILE"] = str(cert)
        r = subprocess.run([sys.executable, "-c", code, url], env=env, capture_output=True, text=True, timeout=60,
                           check=False)
        assert r.stdout.strip() == "lee", r.stderr[-500:]
    finally:
        srv.shutdown()

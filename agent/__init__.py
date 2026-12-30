"""Agente de Vigía (máquinas de análisis y la app de escritorio)."""

import os
import sys


def _from_another_copy(path: str) -> bool:
    """¿El archivo está en la carpeta temporal (`_MEI…`) de otra copia del .exe?"""
    own = getattr(sys, "_MEIPASS", None)
    if own and os.path.normcase(os.path.abspath(path)).startswith(os.path.normcase(os.path.abspath(own)) + os.sep):
        return False
    return any(part.startswith("_MEI") for part in path.replace("\\", "/").split("/"))


def tls_certs() -> str | None:
    """Dónde están los certificados para los videos por https (2 dic).

    El OpenCV que se instala desde noviembre (5.x, con FFmpeg 8) verifica el certificado de los videos por https, y su
    OpenSSL busca los certificados donde estaban en la PC donde se compiló: en Ubuntu (las máquinas) y en Windows (la app)
    no los encuentra y todo video por https falla con «certificate verify failed». Eso es el vivo de Hik-Connect (HLS y
    FLV): las cámaras por Hik-Connect quedaron caídas desde el 21-24 nov con «el video llega pero no se pudo leer»
    (parecía H.265). `tls_verify;0` en las opciones de FFmpeg no alcanza (no llega a la conexión segura); decirle a
    OpenSSL dónde están (`SSL_CERT_FILE`) sí, y se puede hacer con el programa ya andando. Los del sistema si están; si
    no, los de certifi (viene con httpx). Si ya estaba fijado, no se toca, salvo que apunte a la carpeta temporal de
    otra copia del programa: al actualizarse, la app nueva lo hereda de la vieja, que la borra al cerrarse unos segundos
    después (30 dic: la primera vez que abría una versión nueva se cerraba con «FileNotFoundError»)."""
    cur = os.environ.get("SSL_CERT_FILE")
    if cur and os.path.isfile(cur) and not _from_another_copy(cur):
        return cur
    for path in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/cert.pem"):
        if os.path.isfile(path):
            os.environ["SSL_CERT_FILE"] = path
            return path
    try:
        import certifi

        path = certifi.where()
    except Exception:  # noqa: BLE001 - sin certifi, como antes
        return None
    if os.path.isfile(path):
        os.environ["SSL_CERT_FILE"] = path
        return path
    return None


tls_certs()

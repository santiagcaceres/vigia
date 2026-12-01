"""Achicar más barato las imágenes que se analizan y las del clip (30 nov, para que entren más cámaras por máquina sin
perder calidad): cuadrar los «1080p lite» a la mitad justa con «lineal» da lo mismo que «por área»; el cuadro del clip,
«lineal» de fábrica desde el 1 dic (`VIGIA_CLIP_ACHIQUE=area` vuelve a «por área»)."""

from __future__ import annotations

import cv2
import numpy as np

from core.analyzer import Analyzer, clip_interpolation
from core.detectors import Detection
from core.imagen import halving, square_pixels


def _photo(w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (h // 8, w // 8, 3), np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)  # (con bordes y degradés, como una imagen de verdad)
    return np.clip(img.astype(int) + rng.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)


def test_cuadrar_a_la_mitad_justa_da_lo_mismo_que_por_area():
    lite = _photo(960, 1088)
    fast = square_pixels(lite, 2.0, shrink=True)
    slow = cv2.resize(lite, (960, 544), interpolation=cv2.INTER_AREA)
    assert fast.shape == slow.shape == (544, 960, 3)
    assert np.abs(fast.astype(int) - slow.astype(int)).max() <= 1
    # (también con ruido fino, lo peor para «lineal»)
    noise = np.random.default_rng(1).integers(0, 255, (1088, 960, 3), np.uint8)
    d = np.abs(square_pixels(noise, 2.0, shrink=True).astype(int)
               - cv2.resize(noise, (960, 544), interpolation=cv2.INTER_AREA).astype(int))
    assert d.max() <= 1


def test_otra_proporcion_sigue_por_area():
    assert halving(1088, 544) == cv2.INTER_LINEAR
    assert halving(1080, 600) == cv2.INTER_AREA and halving(1081, 540) == cv2.INTER_AREA
    img = _photo(960, 1080)
    out = square_pixels(img, 1.8, shrink=True)
    assert out.shape[0] == 600
    assert np.array_equal(out, cv2.resize(img, (960, 600), interpolation=cv2.INTER_AREA))


def test_el_clip_de_fabrica_va_rapido_y_por_area_solo_si_se_pide(monkeypatch):
    for value in (None, "rapido"):  # (de fábrica, y con el ajuste viejo que quedó en la máquina)
        if value is None:
            monkeypatch.delenv("VIGIA_CLIP_ACHIQUE", raising=False)
        else:
            monkeypatch.setenv("VIGIA_CLIP_ACHIQUE", value)
        assert clip_interpolation(960, 640) == cv2.INTER_LINEAR
        assert clip_interpolation(1280, 640) == cv2.INTER_LINEAR  # (a la mitad justa)
        assert clip_interpolation(1920, 640) == cv2.INTER_AREA  # (achicando más: lineal haría dientes)
    monkeypatch.setenv("VIGIA_CLIP_ACHIQUE", "area")
    assert clip_interpolation(960, 640) == cv2.INTER_AREA


class _Nobody:
    def detect(self, frame):
        return [Detection((40, 20, 90, 110), 0.9)]


def test_el_cuadro_del_clip_rapido_se_parece_al_de_siempre(monkeypatch):
    frame = _photo(960, 576)
    a = Analyzer({}, _Nobody())
    monkeypatch.setenv("VIGIA_CLIP_ACHIQUE", "area")
    slow = a._small(frame)
    monkeypatch.delenv("VIGIA_CLIP_ACHIQUE", raising=False)
    fast = a._small(frame)
    assert fast.shape == slow.shape == (384, 640, 3)
    mse = np.mean((fast.astype(float) - slow.astype(float)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse)
    # lo que se pierde al pasarla a JPEG (calidad 70, como el clip)
    jpg = cv2.imdecode(cv2.imencode(".jpg", slow, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)
    jpeg_psnr = 10 * np.log10(255 ** 2 / np.mean((jpg.astype(float) - slow.astype(float)) ** 2))
    assert psnr > jpeg_psnr  # la diferencia entre los dos métodos es menor que la que ya pone el JPEG

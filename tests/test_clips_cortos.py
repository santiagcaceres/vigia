"""Clips cortos y una alerta por clip (8 dic, el dueño: «quiero que las alertas salgan como antes, con clips más cortos
y de a un tipo de alerta por clip»). Del 22 oct al 8 dic el clip iba desde que apareció la persona hasta que se fue
(hasta 3 minutos: la alerta caía, en la mitad de los casos, pasado el minuto) y desde el 30 nov las alertas que caían
en un clip abierto compartían ese video."""

from __future__ import annotations

import os

from agent.worker import CameraWorker
from core.analyzer import Analyzer
from server.main import Settings
from tests.test_clips_juntos import Rules, Someone, run


def machine_analyzer(at: dict[float, int]) -> Analyzer:
    """El analizador como lo arma una máquina con lo que manda el servidor de fábrica."""
    st = Settings()
    settings = {"clip_pre_seconds": st.clip_pre_seconds, "clip_post_seconds": st.clip_post_seconds,
                "clip_max_seconds": st.clip_max_seconds}
    cfg = {"id": 7, "name": "Góndolas", "connection": {"host": "dvr", "brand": "hikvision"}, "analysis": {}}
    a = CameraWorker(cfg, Someone(), None, None, None, None, settings).analyzer
    a.engine = Rules(at)
    return a


def test_el_servidor_manda_clips_de_10_segundos_antes_y_6_despues(monkeypatch):
    st = Settings()
    assert (st.clip_pre_seconds, st.clip_post_seconds, st.clip_max_seconds) == (10, 6, 16)
    for k in ("CLIP_PRE_SECONDS", "CLIP_POST_SECONDS", "CLIP_MAX_SECONDS"):
        monkeypatch.delenv(k, raising=False)
    env = Settings.from_env()
    assert (env.clip_pre_seconds, env.clip_post_seconds, env.clip_max_seconds) == (10, 6, 16)


def test_el_clip_es_corto_aunque_la_persona_siga_a_la_vista(monkeypatch):
    monkeypatch.delenv("VIGIA_CLIPS_JUNTOS", raising=False)
    # la persona está desde el segundo 0 y sigue hasta el final; la alerta, a los 60 s
    findings, clips = run(machine_analyzer({60.0: -1}), 90)
    (c,) = clips
    assert 59.5 <= c.start_ts + 10 <= 60.5  # 10 s antes (no desde que apareció)
    assert c.end_ts - c.start_ts <= 16.01  # y 6 s después, aunque se la siga viendo
    assert abs(findings[0].ts - c.start_ts - 10) < 0.3  # la alerta, en el segundo 10 del clip


def test_dos_alertas_seguidas_van_cada_una_con_su_clip(monkeypatch):
    monkeypatch.delenv("VIGIA_CLIPS_JUNTOS", raising=False)
    assert "VIGIA_CLIPS_JUNTOS" not in os.environ
    findings, clips = run(machine_analyzer({30.0: -1, 33.0: -1}), 60)
    assert len(findings) == 2 and len(clips) == 2  # antes del 8 dic: un solo clip con las dos
    assert sorted(c.uuid for c in clips) == sorted(f.uuid for f in findings)
    assert all(not c.also for c in clips) and all(f.clip_of is None for f in findings)
    assert all(c.end_ts - c.start_ts <= 16.01 for c in clips)

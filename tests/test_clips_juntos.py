"""Alertas seguidas de la misma cámara comparten el clip (30 nov: en las cajas de Mayorista Alberto ~50 alertas por hora,
casi todas de las mismas personas; cada una bajaba del grabador el mismo tramo y lo volvía a comprimir, y eso era lo que
más procesador gastaba la máquina de AWS)."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

import agent.worker as worker_mod
from agent.worker import CameraWorker
from core.analyzer import Analyzer
from core.detectors import Detection
from core.rules import RuleEvent


class Someone:
    """Una persona siempre a la vista."""

    def detect(self, frame):
        return [Detection((40, 20, 90, 110), 0.9)]


class Rules:
    """En vez de las reglas: avisa en los segundos que se le digan (de la persona que se ve)."""

    def __init__(self, at: dict[float, int]):
        self.at = dict(at)
        self.gestures = None

    def update(self, tracks, ts, size, wall, objects=None):
        out = []
        for t0 in [t for t in self.at if t <= ts + 1e-6]:
            track = self.at.pop(t0)
            tr = next((t for t in tracks if t.visible), None)
            if tr is not None:
                out.append(RuleEvent("mano_bolsa", "media", tr.id if track < 0 else track, None, "prueba", ts, tr.bbox,
                                     {}, track_start_ts=0.0))
        return out

    def current_features(self, *a, **k):
        return {}


def run(analyzer: Analyzer, seconds: float, fps: float = 5.0):
    frame = np.full((120, 160, 3), 90, np.uint8)
    wall = datetime(2026, 11, 30, 10, 0, 0, tzinfo=ZoneInfo("America/Montevideo"))  # (como en las máquinas)
    findings, clips = [], []
    for i in range(int(seconds * fps)):
        ts = i / fps
        frame[:, :, 0] = i % 255  # (que «se mueva»)
        findings += analyzer.process(frame, ts, wall + timedelta(seconds=ts))
        clips += analyzer.take_ready_clips()
    clips += analyzer.flush()
    return findings, clips


def test_dos_alertas_de_la_misma_persona_van_en_un_clip():
    a = Analyzer({}, Someone(), clip_pre=2, clip_post=2, clip_max=60, merge_clips=True)
    a.engine = Rules({5.0: -1, 12.0: -1, 20.0: -1})
    findings, clips = run(a, 30)
    assert len(findings) == 3
    assert len(clips) == 1  # un solo video
    c = clips[0]
    assert c.uuid == findings[0].uuid and c.also == [findings[1].uuid, findings[2].uuid]
    assert c.end_ts >= 20.0 + 2 - 0.3  # cubre los segundos de después de la última
    # cada una le dice al servidor en qué clip cae (7 dic: así va como una sola alerta para revisar)
    assert "clip_of" not in findings[0].meta()
    assert [f.meta()["clip_of"] for f in findings[1:]] == [findings[0].uuid] * 2


def test_sin_juntar_cada_alerta_tiene_su_clip():
    a = Analyzer({}, Someone(), clip_pre=2, clip_post=2, clip_max=60)  # (de fábrica: como antes)
    a.engine = Rules({5.0: -1, 12.0: -1})
    _findings, clips = run(a, 20)
    assert len(clips) == 2 and all(not c.also for c in clips)


def test_no_se_junta_si_el_tope_no_alcanza_o_si_pide_segundos_de_antes():
    # el tope del clip (12 s desde que arranca) no le deja a la segunda alerta sus segundos de después
    a = Analyzer({}, Someone(), clip_pre=2, clip_post=2, clip_max=12, merge_clips=True)
    a.engine = Rules({5.0: -1, 11.0: -1})
    _f, clips = run(a, 20)
    assert len(clips) == 2
    # la otra persona estaba desde antes de que arrancara el clip abierto: necesita su comienzo, va aparte
    b = Analyzer({}, Someone(), clip_pre=2, clip_post=2, clip_max=60, merge_clips=True, lead_seconds=0.0)
    host = b._host_clip
    b._pending = []
    assert host(0.0, 5.0) is None


def test_el_worker_baja_un_solo_tramo_y_se_lo_da_a_las_dos(tmp_path, monkeypatch):
    cfg = {"id": 3, "name": "Frente Caja", "connection": {"host": "dvr", "brand": "hikvision"}, "analysis": {}}
    out = worker_mod.Outbox(tmp_path, None)
    monkeypatch.setenv("VIGIA_CLIPS_JUNTOS", "si")
    monkeypatch.setenv("VIGIA_COTEJO", "no")  # (acá el «video» del grabador es de mentira: no hay con qué comparar)
    w = CameraWorker(cfg, Someone(), None, out, None, None, {"clip_pre_seconds": 2, "clip_post_seconds": 2})
    a = w.analyzer
    assert a.merge_clips
    a.engine = Rules({5.0: -1, 9.0: -1})
    findings, clips = run(a, 15)
    for f in findings:
        out.add_event(w.id, f.meta(), b"jpg")
        w._findings[f.uuid] = f
    bajadas = []

    def download(cam, start, end, path):
        bajadas.append((start, end))
        path.write_bytes(b"video")
        return True
    monkeypatch.setattr(worker_mod, "download_nvr_clip", download)
    monkeypatch.setattr(worker_mod, "video_duration", lambda path: 60.0)  # (el «video» es de mentira: entero)
    monkeypatch.setattr(worker_mod, "write_mp4", lambda frames, path: bool(path.write_bytes(b"de la maquina")))

    class Ya:  # (la cola de pedidos al grabador, sin esperar a que lo tenga escrito)
        def full(self):
            return False

        def submit(self, delay, fn):
            fn()
    monkeypatch.setattr(worker_mod.grabador, "later", lambda: Ya())
    (c,) = clips
    w._make_clip(c, w._findings.pop(c.uuid), [(u, w._findings.pop(u)) for u in c.also])
    assert len(bajadas) == 1  # una sola vez del grabador
    start, end = bajadas[0]
    assert end - start >= timedelta(seconds=9 + 2 - c.start_ts - 0.3)  # hasta después de la segunda
    import json
    # las dos salieron primero con el clip de la máquina...
    assert [json.loads((tmp_path / f.uuid / "clip.json").read_text())["source"] for f in findings] == ["buffer"] * 2
    # ...y el del grabador las reemplaza a las dos: el mismo archivo, cada una con su segundo
    infos = [json.loads((tmp_path / f"{f.uuid}-g" / "clip.json").read_text()) for f in findings]
    assert [i["source"] for i in infos] == ["nvr", "nvr"]
    assert infos[0]["offset_s"] < infos[1]["offset_s"]  # cada una en su segundo
    assert abs(infos[1]["offset_s"] - infos[0]["offset_s"] - 4.0) < 0.5
    for f in findings:
        assert (tmp_path / f"{f.uuid}-g" / "clip.mp4").read_bytes() == b"video"
        assert json.loads((tmp_path / f"{f.uuid}-g" / "meta.json").read_text()) | {"queued_at": 0} == {
            "uuid": f.uuid, "replace": True, "queued_at": 0}


def test_sin_grabador_el_clip_del_buffer_tambien_se_comparte(tmp_path, monkeypatch):
    monkeypatch.setenv("VIGIA_CLIPS_JUNTOS", "si")
    cfg = {"id": 4, "name": "Caja", "connection": {"host": "dvr", "brand": "hikvision", "nvr_clips": False},
           "analysis": {}}
    out = worker_mod.Outbox(tmp_path, None)
    w = CameraWorker(cfg, Someone(), None, out, None, None, {"clip_pre_seconds": 2, "clip_post_seconds": 2})
    w.analyzer.engine = Rules({3.0: -1, 6.0: -1})
    findings, clips = run(w.analyzer, 10)
    for f in findings:
        out.add_event(w.id, f.meta(), b"jpg")
    escritos = []

    def write(frames, path):
        escritos.append(len(frames))
        path.write_bytes(b"mp4")
        return True
    monkeypatch.setattr(worker_mod, "write_mp4", write)
    (c,) = clips
    w._make_clip(c, findings[0], [(findings[1].uuid, findings[1])])
    assert len(escritos) == 1
    assert (tmp_path / findings[1].uuid / "clip.mp4").exists()


def test_de_fabrica_cada_alerta_con_su_clip_y_se_puede_volver_a_juntar(monkeypatch):
    """8 dic, el dueño: «de a un tipo de alerta por clip». Juntar queda solo con `VIGIA_CLIPS_JUNTOS=si`."""
    monkeypatch.delenv("VIGIA_CLIPS_JUNTOS", raising=False)
    assert not worker_mod.merge_clips()
    cfg = {"id": 5, "name": "Góndola", "connection": {"host": "dvr", "brand": "hikvision"}, "analysis": {}}
    assert not CameraWorker(cfg, Someone(), None, None, None, None, {}).analyzer.merge_clips
    monkeypatch.setenv("VIGIA_CLIPS_JUNTOS", "si")
    assert worker_mod.merge_clips()
    monkeypatch.setenv("VIGIA_CLIPS_JUNTOS", "no")
    assert not worker_mod.merge_clips()


# ---- los clips del grabador con la placa entera (`VIGIA_CLIPS_ESCALA=placa`): los cuadros no bajan a la memoria
def test_clip_del_grabador_con_la_placa_entera_y_si_falla_como_siempre(monkeypatch, tmp_path):
    from core import clips

    monkeypatch.setattr(clips, "_nvenc", {"ok": True, "off_until": 0.0})
    monkeypatch.setattr(clips, "_whole", {"off_until": 0.0})
    monkeypatch.setattr(clips.shutil, "which", lambda name: f"/usr/bin/{name}")
    seen, answers = [], []

    def run(cmd, **kw):
        seen.append(cmd)
        bad = answers.pop(0) if answers else None
        if bad:
            return type("R", (), {"returncode": 1, "stderr": bad.encode()})()
        (tmp_path / "out.mp4").write_bytes(b"x")
        return type("R", (), {"returncode": 0, "stderr": b""})()
    monkeypatch.setattr(clips.subprocess, "run", run)
    # de fábrica, como siempre: la placa decodifica y comprime, achica el procesador
    assert clips.transcode_h264("rtsp://grabador/tramo", tmp_path / "out.mp4", duration=30)
    assert "-hwaccel_output_format" not in seen[-1] and "-pix_fmt" in seen[-1]
    monkeypatch.setenv("VIGIA_CLIPS_ESCALA", "placa")
    assert clips.transcode_h264("rtsp://grabador/tramo", tmp_path / "out.mp4", duration=30)
    cmd = seen[-1]
    assert cmd[cmd.index("-hwaccel_output_format") + 1] == "cuda" and cmd.index("-hwaccel_output_format") < cmd.index("-i")
    assert any(a.startswith("scale_cuda=") for a in cmd) and "-pix_fmt" not in cmd and "h264_nvenc" in cmd
    # un video que la placa entera no puede (10 bits): ese clip sale como siempre y por una hora no se prueba así
    answers.append("Impossible to convert between the formats supported by the filter")
    assert clips.transcode_h264("rtsp://grabador/tramo", tmp_path / "out.mp4", duration=30)
    assert "-hwaccel_output_format" in seen[-2] and "-hwaccel_output_format" not in seen[-1] and "h264_nvenc" in seen[-1]
    assert clips.use_gpu()  # (la placa sigue comprimiendo)
    clips.transcode_h264("a.mp4", tmp_path / "out.mp4")
    assert "-hwaccel_output_format" not in seen[-1]


def test_cuanto_espera_el_detector_para_juntar_cuadros(monkeypatch):
    from core.detectors import batch_wait

    monkeypatch.delenv("VIGIA_LOTE_ESPERA_MS", raising=False)
    assert batch_wait() == 0.008
    monkeypatch.setenv("VIGIA_LOTE_ESPERA_MS", "20")
    assert batch_wait() == 0.02
    monkeypatch.setenv("VIGIA_LOTE_ESPERA_MS", "x")
    assert batch_wait() == 0.008

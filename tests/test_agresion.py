"""Agresiones y caídas por esqueletos (core/agresion.py): con personas simuladas (17 puntos de COCO) a 5 cuadros por
segundo. Avisan: agarre con forcejeo, golpes, empujón, caída (también si el seguimiento le cambia el número al caer).
No avisan: mano en el hombro tranquila, abrazo, caminar de la mano, señalar de lejos, rozar al pasar, agacharse a
levantar algo, sentarse y salir por el borde de la imagen."""

import math

import pytest

from core.agresion import AGRESION, CAIDA, AggressionConfig, AggressionEngine, body_of

H = 200.0  # alto de las personas (px); el torso mide ~0,33·H
STEP = 0.2  # 5 cuadros por segundo
SIZE = (1280, 720)


def skel(cx, top, h=H, lw=None, rw=None, la=None, ra=None, lying=False, bend=False, sit=False):
    """Una persona: (recuadro, 17 puntos). `lw`/`rw`: muñecas izquierda y derecha (si no, colgando al costado);
    `la`/`ra`: tobillos. `lying`: acostada en el piso (la cabeza a la izquierda); `bend`: agachada a levantar algo
    (torso horizontal, caderas altas); `sit`: sentada."""
    if lying:  # acostada: todo a la misma altura, cerca del piso
        floor = top + h
        y = floor - 0.12 * h
        xs = {0: -0.45, 1: -0.46, 2: -0.46, 3: -0.43, 4: -0.43, 5: -0.3, 6: -0.3, 7: -0.15, 8: -0.15, 9: 0.0, 10: 0.0,
              11: 0.03, 12: 0.03, 13: 0.25, 14: 0.25, 15: 0.45, 16: 0.45}
        kp = [[cx + xs[i] * h, y + (0.03 * h if i % 2 else -0.03 * h), 0.9] for i in range(17)]
        return (cx - 0.5 * h, floor - 0.25 * h, cx + 0.5 * h, floor), kp
    if bend:  # agachada: caderas a media altura, torso horizontal hacia la izquierda, cabeza baja
        floor = top + h
        hip_y = floor - 0.5 * h
        kp = [[0, 0, 0.9] for _ in range(17)]
        for i, (x, y) in {0: (-0.42, 0.0), 1: (-0.43, -0.01), 2: (-0.43, -0.01), 3: (-0.4, 0.0), 4: (-0.4, 0.0),
                          5: (-0.3, -0.03), 6: (-0.3, 0.03), 7: (-0.3, 0.12), 8: (-0.3, 0.14), 9: (-0.3, 0.3),
                          10: (-0.3, 0.32), 11: (0.0, -0.02), 12: (0.0, 0.02), 13: (0.0, 0.25), 14: (0.0, 0.25),
                          15: (0.0, 0.49), 16: (0.0, 0.49)}.items():
            kp[i] = [cx + x * h, hip_y + y * h, 0.9]
        return (cx - 0.48 * h, hip_y - 0.08 * h, cx + 0.05 * h, floor), kp
    f = 0.68 if sit else 1.0
    y = lambda r: top + r * h * f
    kp = [[cx, y(0.07), 0.9], [cx - 0.02 * h, y(0.06), 0.9], [cx + 0.02 * h, y(0.06), 0.9],
          [cx - 0.04 * h, y(0.07), 0.9], [cx + 0.04 * h, y(0.07), 0.9],
          [cx - 0.11 * h, y(0.19), 0.9], [cx + 0.11 * h, y(0.19), 0.9],
          [cx - 0.13 * h, y(0.34), 0.9], [cx + 0.13 * h, y(0.34), 0.9],
          [cx - 0.13 * h, y(0.47), 0.9], [cx + 0.13 * h, y(0.47), 0.9],
          [cx - 0.07 * h, y(0.52), 0.9], [cx + 0.07 * h, y(0.52), 0.9],
          [cx - 0.07 * h, y(0.74), 0.9], [cx + 0.07 * h, y(0.74), 0.9],
          [cx - 0.07 * h, y(0.96), 0.9], [cx + 0.07 * h, y(0.96), 0.9]]
    if sit:  # sentada: las piernas hacia adelante, más ancho
        kp[13] = [cx - 0.07 * h, y(0.6), 0.9]
        kp[14] = [cx + 0.25 * h, y(0.6), 0.9]
        kp[15] = [cx + 0.25 * h, y(1.0), 0.9]
        kp[16] = [cx + 0.25 * h, y(1.0), 0.9]
    for i, p in ((9, lw), (10, rw), (15, la), (16, ra)):
        if p is not None:
            kp[i] = [p[0], p[1], 0.9]
    x2 = cx + (0.32 if sit else 0.15) * h
    return (cx - 0.15 * h, top, x2, top + h * f), kp


def person(pid, box_kp):
    box, kp = box_kp
    return {"id": pid, "box": list(box), "kp": kp}


def run(frames, cfg=None):
    """`frames`: lista de listas de personas (una por cuadro). Devuelve los avisos con su segundo."""
    eng = AggressionEngine(cfg or AggressionConfig.all_on())
    out = []
    for i, people in enumerate(frames):
        for hit in eng.update(i * STEP, people, SIZE):
            out.append((round(i * STEP, 1), hit))
    return out, eng


def torso_point(cx, top, h=H, r=0.3):
    return (cx, top + r * h)


def test_agarre_con_forcejeo_avisa():
    frames = []
    for i in range(20):  # 4 s
        j = 1 if i % 2 else -1  # se sacuden: las caderas de cada una van y vienen
        ax, bx = 300 + 18 * j, 420 - 18 * j
        rw = (bx - 0.05 * H, 260 + 0.3 * H)  # la mano de A sobre el cuerpo de B
        b_flail = (bx + 0.2 * H, 260 + (0.1 if j > 0 else 0.45) * H)  # B se quiere soltar: sacude el otro brazo
        frames.append([person(1, skel(ax, 260, rw=rw)), person(2, skel(bx, 260, rw=b_flail))])
    hits, _ = run(frames)
    assert [(h.type, h.kind, h.actor, h.other) for _t, h in hits][:1] == [(AGRESION, "agarre", 1, 2)]
    t, h = hits[0]
    assert 1.4 <= t <= 2.2 and h.features["ag_agitation"] >= 1.2 and "agarró a #2" in h.description


def test_mano_en_el_hombro_tranquila_o_abrazo_no_avisan():
    calm, hug = [], []
    for i in range(25):  # 5 s, con el temblor de la postura (±1 px)
        n = (i % 3) - 1
        rw = (420 - 0.1 * H + n, 260 + 0.2 * H)  # mano de A en el hombro de B
        calm.append([person(1, skel(300 + n, 260, rw=rw)), person(2, skel(420 - n, 260))])
        # abrazo: muy juntas, cada una con la mano sobre el cuerpo de la otra
        hug.append([person(1, skel(330 + n, 260, rw=(380, 260 + 0.3 * H))),
                    person(2, skel(390 - n, 260, lw=(340, 260 + 0.3 * H)))])
    assert run(calm)[0] == [] and run(hug)[0] == []


def test_caminar_de_la_mano_no_es_contacto():
    frames = []
    for i in range(25):
        x = 200 + 18 * i  # caminan juntas (~2,7 torsos por segundo)
        sw = 0.1 * H * math.sin(i)  # el brazo libre se balancea
        frames.append([person(1, skel(x, 260, rw=(x + 0.2 * H, 260 + 0.47 * H), lw=(x - 0.13 * H + sw, 260 + 0.45 * H))),
                       person(2, skel(x + 0.38 * H, 260, lw=(x + 0.2 * H, 260 + 0.47 * H)))])
    hits, eng = run(frames)
    assert hits == [] and eng.progress(1, 24 * STEP) == []


def _punches(times, reach=1.0):
    """A (x 300) le pega a B (x 430) en la cabeza en los cuadros `times` (la mano va de la guardia a la cabeza en un
    cuadro y vuelve al siguiente). `reach` < 1: la mano se frena antes de llegar (señalar)."""
    frames = []
    guard = (300 + 0.1 * H, 260 + 0.2 * H)
    head = (430, 260 + 0.07 * H)
    for i in range(20):
        rw = guard
        if i in times:
            rw = (guard[0] + (head[0] - guard[0]) * reach, guard[1] + (head[1] - guard[1]) * reach)
        frames.append([person(1, skel(300, 260, rw=rw)), person(2, skel(430, 260))])
    return frames


def test_dos_golpes_avisan_y_senalar_de_lejos_no():
    hits, _ = run(_punches({5, 8}))
    assert [(h.kind, h.actor, h.other) for _t, h in hits] == [("golpe", 1, 2)]
    assert hits[0][1].features["ag_strikes"] == 2
    assert run(_punches({5, 8}, reach=0.45))[0] == []  # la mano se frena lejos: señalar o gesticular
    assert run(_punches({5}))[0] == []  # un solo golpe, y la otra persona ni se mueve


def test_un_golpe_con_sacudida_avisa():
    frames = _punches({5})
    for i in (6, 7):  # B se sacude hacia atrás después del golpe
        box, kp = skel(430 + 40 * (i - 5), 260)
        frames[i][1] = {"id": 2, "box": list(box), "kp": kp}
    hits, _ = run(frames)
    assert [(h.kind, h.features["ag_reacted"]) for _t, h in hits] == [("golpe", 1.0)]


def test_empujon_avisa_y_rozar_al_pasar_no():
    frames = []
    bx = 420.0
    for i in range(15):
        if 3 <= i <= 4:  # las dos manos de A sobre el pecho de B (B quieta)
            frames.append([person(1, skel(300, 260, rw=(bx - 0.05 * H, 260 + 0.28 * H),
                                          lw=(bx - 0.08 * H, 260 + 0.32 * H))), person(2, skel(bx, 260))])
            continue
        if i >= 5:
            bx += 45 if i <= 7 else 0  # B sale despedida (~3,4 torsos por segundo)
        frames.append([person(1, skel(300, 260)), person(2, skel(bx, 260))])
    hits, _ = run(frames)
    assert [(h.kind, h.actor, h.other) for _t, h in hits] == [("empujon", 1, 2)]
    # alguien que pasa caminando y roza a A: ya se estaba yendo cuando la tocó
    frames = []
    for i in range(15):
        bx = 340 + 30 * i
        rw = (bx - 0.05 * H, 260 + 0.3 * H) if i == 3 else None
        frames.append([person(1, skel(300, 260, rw=rw)), person(2, skel(bx, 260))])
    assert run(frames)[0] == []


def _fall_frames(down, change_id=False, stand=10, after=20):
    frames = [[person(1, skel(400, 260))] for _ in range(stand)]  # parada 2 s
    frames.append([person(1, skel(400, 260 + 0.25 * H, h=0.75 * H))])  # cayendo
    pid = 2 if change_id else 1
    frames += [[person(pid, down())] for _ in range(after)]
    return frames


def test_caida_avisa_aunque_le_cambien_el_numero():
    for change in (False, True):
        hits, _ = run(_fall_frames(lambda: skel(400, 260), change) if False else
                      _fall_frames(lambda: skel(400, 260, lying=True), change))
        assert [(h.type, h.kind) for _t, h in hits] == [(CAIDA, "caida")], change
        t, h = hits[0]
        assert 2.0 <= t - 2.2 <= 2.6 and h.actor == (2 if change else 1)


def test_agacharse_sentarse_o_salir_por_abajo_no_es_caida():
    assert run(_fall_frames(lambda: skel(400, 260, bend=True)))[0] == []
    assert run(_fall_frames(lambda: skel(400, 260, sit=True)))[0] == []
    # sale por abajo: el recuadro queda cortado por el borde (bajo y ancho, como acostada)
    out = _fall_frames(lambda: ((300, 650, 500, 720), skel(400, 610, lying=True)[1]))
    assert run(out)[0] == []
    # acostarse despacio (pasa por sentada varios segundos): tampoco
    slow = [[person(1, skel(400, 260))] for _ in range(10)] + [[person(1, skel(400, 260, sit=True))] for _ in range(15)]
    slow += [[person(1, skel(400, 260, lying=True))] for _ in range(20)]
    assert run(slow)[0] == []


def test_cada_cosa_se_apaga_y_no_se_repite_enseguida():
    frames = _punches({5, 8, 12, 15})
    hits, _ = run(frames)
    assert len(hits) == 1  # (dentro del enfriamiento: un solo aviso por los mismos dos)
    assert run(frames, AggressionConfig(enabled=("agarre", "empujon", "caida")))[0] == []
    assert run(_fall_frames(lambda: skel(400, 260, lying=True)), AggressionConfig(enabled=("golpe",)))[0] == []


def test_personas_chicas_no_se_miran_para_agarres_ni_golpes():
    frames = _punches({5, 8})
    small = AggressionConfig(enabled=("golpe",), min_person_px=300)  # (300 px en un cuadro de 360: nadie llega)
    assert run(frames, small)[0] == []


def test_progreso_para_dibujar():
    frames = []
    for i in range(6):
        j = 1 if i % 2 else -1
        bx = 420 - 18 * j
        frames.append([person(1, skel(300 + 18 * j, 260, rw=(bx - 0.05 * H, 260 + 0.3 * H))),
                       person(2, skel(bx, 260, rw=(bx + 0.2 * H, 260 + (0.1 if j > 0 else 0.45) * H)))])
    _hits, eng = run(frames)
    lines = eng.progress(1, 5 * STEP)
    assert lines and lines[0][0].startswith("AGARRA A #2 1.0/1.5s") and lines[0][1] is False
    assert all(t.isascii() for t, _ in lines)


def test_configuracion():
    cfg = AggressionConfig.from_dict({"enabled": ["golpe", "caida"], "fall_seconds": 3})
    assert cfg.enabled == ("golpe", "caida") and cfg.fall_seconds == 3.0
    assert cfg.to_dict(compact=True) == {"enabled": ["golpe", "caida"], "fall_seconds": 3.0}
    for bad in ({"enabled": ["patada"]}, {"fall_seconds": -1}, {"otra": 1}, {"enabled": "golpe"},
                {"strike_speed": "rápido"}):
        with pytest.raises(ValueError):
            AggressionConfig.from_dict(bad)
    # las máquinas leen sin trabarse con lo de una versión más nueva
    lax = AggressionConfig.from_dict({"enabled": ["golpe", "patada"], "otra": 1, "fall_seconds": -1}, strict=False)
    assert lax.enabled == ("golpe",) and lax.fall_seconds == 2.0
    assert AggressionConfig.from_dict(None).enabled == ()
    assert AggressionConfig.all_on().min_height(720) == 180.0


def test_entradas_raras_no_rompen():
    eng = AggressionEngine()
    assert eng.update(0.0, [{"id": 1, "box": [0, 0, 0, 0], "kp": None}, {"id": "x", "box": [1, 2, 3, 4]},
                            {"id": 3, "box": [10, 10, 50, 120], "kp": [[1, 2]]},
                            {"id": 4, "box": [10, 10, 50, 120], "kp": [[float("nan"), 0, 1]] * 17}], SIZE) == []
    assert eng.update(float("nan"), [], SIZE) == []
    assert eng.update(5.0, [], SIZE) == [] and eng.update(1.0, [], SIZE) == []  # el reloj vuelve atrás: de cero
    assert body_of(None, (0, 0, 10, 30)) is not None and body_of(None, (0, 0, 10, 30)).posed is False

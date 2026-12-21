"""Intimidación (plan «Prevenir acoso», core/agresion.py): una persona se aparta y la otra se le vuelve a poner encima,
o un amago de golpe que hace echarse atrás a la otra. Con esqueletos simulados a 5 cuadros por segundo.

Avisan: se aparta y se le vuelve a acercar dos veces; una vez si además la tocó; un amago con la otra persona que se
echa atrás. No avisan: una sola vez sin tocarla, caminar una detrás de la otra, conversar sin moverse, quien se acerca
y se va, quien se aparta y vuelve sola, un amago sin que la otra se mueva, y nada de esto con el plan «Violencia y
acoso» (que no mira la intimidación)."""

import pytest

from core.agresion import (AGRESION, HARASSMENT_KINDS, INTIMIDACION, VIOLENCE_KINDS, AggressionConfig,
                           AggressionEngine)
from tests.test_agresion import H, SIZE, STEP, person, skel

ACOSO = AggressionConfig.for_plans(harassment=True)
TOP = 260
GAP = 70.0  # entre las dos, cerca: ~1,06 torsos (el torso mide 0,33·H = 66 px)
BACK = 60.0  # un paso corto para atrás (~0,9 torsos)


def run(frames, cfg=ACOSO):
    eng = AggressionEngine(cfg)
    out = []
    for i, people in enumerate(frames):
        for hit in eng.update(i * STEP, people, SIZE):
            out.append((round(i * STEP, 1), hit))
    return out, eng


def scene(steps, a0=300.0, b0=None, **kw):
    """`steps`: por cuadro, (lo que se mueve A, lo que se mueve B) en píxeles (positivo = hacia la derecha; B está a
    la derecha de A). Devuelve los cuadros con las dos personas."""
    ax, bx = a0, a0 + GAP if b0 is None else b0
    frames = []
    for i, (da, db) in enumerate(steps):
        ax, bx = ax + da, bx + db
        n = (i % 3) - 1  # el temblor de la postura
        frames.append([person(1, skel(ax + n, TOP, **kw)), person(2, skel(bx - n, TOP))])
    return frames


STILL = [(0, 0)]
B_STEPS_BACK = [(0, BACK / 2)] * 2  # B se aparta (2 cuadros)
A_FOLLOWS = [(BACK / 2, 0)] * 2  # A se le vuelve a poner encima
CYCLE = B_STEPS_BACK + STILL * 2 + A_FOLLOWS + STILL * 3


def kinds(hits):
    return [(h.type, h.kind, h.actor, h.other) for _t, h in hits]


def test_se_aparta_dos_veces_y_se_le_vuelve_a_poner_encima_avisa():
    hits, _ = run(scene(STILL * 5 + CYCLE + CYCLE + STILL * 5))
    assert kinds(hits) == [(INTIMIDACION, "intimidacion", 1, 2)]
    t, h = hits[0]
    assert "posible intimidación a #2" in h.description and "2 veces" in h.description
    assert h.features["ag_cycles"] == 2.0 and h.features["ag_touch"] == 0.0 and h.features["ag_feint"] == 0.0
    assert 2.5 <= t <= 4.5  # al completarse el segundo «se apartó y se le volvió a acercar»


def test_una_sola_vez_sin_tocarla_no_avisa_y_con_la_mano_encima_si():
    assert run(scene(STILL * 5 + CYCLE + STILL * 20))[0] == []
    # la misma escena, pero antes A le pone la mano en el brazo un segundo (tranquilo: no es un agarre con forcejeo)
    ax = 300.0
    hand = (ax + GAP - 0.12 * H, TOP + 0.25 * H)  # sobre el brazo izquierdo de B
    frames = scene(STILL * 6, rw=hand) + scene(STILL * 7 + CYCLE + STILL * 5)
    hits, _ = run(frames)
    assert kinds(hits) == [(INTIMIDACION, "intimidacion", 1, 2)]
    assert "la tocó" in hits[0][1].description and hits[0][1].features["ag_touch"] == 1.0
    # si se aparta de golpe con la mano todavía encima, lo ve el empujón (el mismo aviso de violencia o acoso)
    hits, _ = run(scene(STILL * 6, rw=hand) + scene(CYCLE + STILL * 5))
    assert kinds(hits) == [(AGRESION, "empujon", 1, 2)]


def test_lo_normal_no_avisa():
    # una camina detrás de la otra, pegadas (un pasillo, la fila que avanza)
    assert run(scene([(18, 18)] * 40))[0] == []
    # conversan sin moverse, 12 s
    assert run(scene(STILL * 60))[0] == []
    # A se acerca, se va y vuelve, dos veces; B no se mueve
    a_leaves = [(-BACK / 2, 0)] * 2 + STILL * 2 + [(BACK / 2, 0)] * 2 + STILL * 3
    assert run(scene(STILL * 5 + a_leaves + a_leaves + STILL * 5))[0] == []
    # B se aparta y vuelve sola, dos veces (acomoda algo, mira para otro lado)
    b_returns = [(0, BACK / 2)] * 2 + STILL * 2 + [(0, -BACK / 2)] * 2 + STILL * 3
    assert run(scene(STILL * 5 + b_returns + b_returns + STILL * 5))[0] == []
    # B se aparta y A no la sigue
    assert run(scene(STILL * 5 + B_STEPS_BACK + STILL * 40))[0] == []
    # se van las dos juntas después de conversar (B adelante, A atrás)
    assert run(scene(STILL * 10 + [(0, 20)] * 1 + [(20, 20)] * 30))[0] == []


def test_dos_veces_pero_muy_separadas_en_el_tiempo_no_avisa():
    hits, _ = run(scene(STILL * 5 + CYCLE + STILL * 70 + CYCLE + STILL * 5))  # 14 s entre una y otra
    assert hits == []


def test_el_plan_de_violencia_no_mira_la_intimidacion():
    assert "intimidacion" not in VIOLENCE_KINDS and "intimidacion" in HARASSMENT_KINDS
    assert "caida" not in HARASSMENT_KINDS and AggressionConfig.all_on().enabled == VIOLENCE_KINDS
    assert run(scene(STILL * 5 + CYCLE + CYCLE + STILL * 5), AggressionConfig.all_on())[0] == []


def test_amago_de_golpe_con_la_otra_que_se_echa_atras_avisa():
    ax, bx = 300.0, 300.0 + 1.9 * 66  # a casi dos torsos: no están encima
    rest = (ax + 0.13 * H, TOP + 0.47 * H)  # la mano colgando
    near_head = (bx - 0.45 * 66 - 40, TOP + 0.1 * H)  # frena a ~0,6 torsos de la cabeza de B, sin tocarla
    frames = [[person(1, skel(ax, TOP)), person(2, skel(bx, TOP))] for _ in range(5)]
    frames.append([person(1, skel(ax, TOP, rw=near_head)), person(2, skel(bx, TOP))])  # el amago
    frames.append([person(1, skel(ax, TOP, rw=near_head)), person(2, skel(bx + 45, TOP))])  # B se echa atrás
    frames += [[person(1, skel(ax, TOP, rw=rest)), person(2, skel(bx + 45, TOP))] for _ in range(5)]
    hits, _ = run(frames)
    assert kinds(hits) == [(INTIMIDACION, "intimidacion", 1, 2)]
    assert "amagó" in hits[0][1].description and hits[0][1].features["ag_feint"] == 1.0
    # el mismo movimiento de la mano sin que la otra persona se mueva (señalar algo, saludar): nada
    quiet = frames[:5] + [[person(1, skel(ax, TOP, rw=near_head)), person(2, skel(bx, TOP))] for _ in range(7)]
    assert run(quiet)[0] == []


def test_de_medio_cuerpo_sin_caderas_a_la_vista_tambien_se_mide():
    """Sentadas o tapadas de la cintura para abajo (un mostrador, un asiento): alcanza con ver los hombros."""
    frames = scene(STILL * 5 + CYCLE + CYCLE + STILL * 5)
    for people in frames:
        for p in people:
            for i in range(11, 17):  # caderas, rodillas y tobillos: no se ven
                p["kp"][i][2] = 0.05
    assert kinds(run(frames)[0]) == [(INTIMIDACION, "intimidacion", 1, 2)]


def test_un_solo_aviso_por_pareja_aunque_haya_agarre_e_intimidacion():
    # forcejeo (agarre) y, enseguida, se aparta y se le vuelve a acercar dos veces: un aviso, no dos
    frames = []
    for i in range(12):
        j = 1 if i % 2 else -1
        ax, bx = 300 + 18 * j, 300 + GAP + 20 - 18 * j
        rw = (bx - 0.05 * H, TOP + 0.3 * H)
        flail = (bx + 0.2 * H, TOP + (0.1 if j > 0 else 0.45) * H)
        frames.append([person(1, skel(ax, TOP, rw=rw)), person(2, skel(bx, TOP, rw=flail))])
    frames += scene(STILL * 3 + CYCLE + CYCLE + STILL * 3)
    hits, _ = run(frames)
    assert kinds(hits) == [(AGRESION, "agarre", 1, 2)]


def test_configuracion():
    cfg = AggressionConfig.for_plans(violence=True, harassment=True)
    assert cfg.enabled == ("agarre", "golpe", "empujon", "caida", "intimidacion")
    assert AggressionConfig.for_plans().enabled == ()
    d = ACOSO.to_dict(compact=True)
    assert d == {"enabled": ["agarre", "golpe", "empujon", "intimidacion"]}  # lo de siempre no viaja
    again = AggressionConfig.from_dict({**d, "intim_cycles": 3, "intim_window": 20})
    assert again.intim_cycles == 3 and again.intim_window == 20 and again.enabled == ACOSO.enabled
    with pytest.raises(ValueError):
        AggressionConfig.from_dict({"intim_cycles": 0})
    # una máquina lee tolerante: un tipo que todavía no conoce se ignora
    assert AggressionConfig.from_dict({"enabled": ["agarre", "algo_nuevo"]}, strict=False).enabled == ("agarre",)
    # con 3 veces pedidas, dos no alcanzan
    assert run(scene(STILL * 5 + CYCLE + CYCLE + STILL * 5), again)[0] == []


def test_lo_que_va_midiendo_se_puede_mostrar():
    eng = AggressionEngine(ACOSO)
    frames = scene(STILL * 5 + CYCLE + B_STEPS_BACK + STILL)
    seen = []
    for i, people in enumerate(frames):
        eng.update(i * STEP, people, SIZE)
        seen += [t for t, _hot in eng.progress(1, i * STEP)]
    assert any("SE APARTA" in t for t in seen) and any(t.startswith("ENCIMA DE #2 1/2") for t in seen)

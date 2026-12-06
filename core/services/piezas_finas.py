"""Piezas más finas que la placa: cuándo una pieza NO es una placa.

Una pieza se corta en 2D y se arma como contorno × espesor de la placa (3 mm de MDF, o
sea 0.003·escala metros de edificio). Si su material, en el plano, es más angosto que ese
espesor, armada queda PARADA DE CANTO: es más profunda que ancha. Vista en 3D ya no es una
placa sino una lámina perpendicular a su plano. Una tira recta así ya se avisaba (por su
rectángulo envolvente), pero una tira que dobla —un marco, una L, una U, el borde en
serrucho del antepecho de una escalera— tiene la caja grande y el material igual de fino:
en el visor se ve como una superficie plegada (huellas y contrahuellas) y salía sin aviso.

Acá se mide el ANCHO DEL MATERIAL, no el de la caja: qué parte del material de la pieza
es más ancha que el espesor de la placa (apertura morfológica con un disco de ese
diámetro). Si es menos de la mitad, la pieza es "más fina que la placa".

Si además la pieza toca, EN SU MISMO PLANO, a otra pieza, es un pedazo de la placa de esa
otra que quedó suelto (el archivo traía el borde con otro material, o el modelo lo partió):
lo natural es cortarlas juntas. Eso se le ofrece al usuario; no se hace solo.
"""
from __future__ import annotations

from typing import Dict, List, Optional

PLATE_THICKNESS_M = 0.003
# Menos de esta parte del material más ancha que la placa = pieza más fina que la placa.
FRACCION_PLACA_MIN = 0.5


# Memoria del material de cada pieza. El aviso de `_decompose` y el reporte de
# verificación miden las MISMAS piezas en el mismo pedido, y entre un clic y el siguiente
# casi todas siguen iguales (la sesión reusa sus aristas). La clave es la identidad de la
# lista de aristas, verificada (se guarda la lista misma), como `_MEMO_NIVELES`.
_MEMO_MATERIAL: Dict[int, tuple] = {}
_MAX_MEMO_MATERIAL = 20_000


def _material(p):
    e = _MEMO_MATERIAL.get(id(p.edges))
    if e is not None and e[0] is p.edges and e[1] == len(p.edges):
        return e[2]
    m = _material_calculado(p)
    if len(_MEMO_MATERIAL) >= _MAX_MEMO_MATERIAL:
        _MEMO_MATERIAL.clear()
    _MEMO_MATERIAL[id(p.edges)] = (p.edges, len(p.edges), m)
    return m


def _material_calculado(p):
    from core.review_generate import _material_de_la_pieza

    try:
        aristas = [e for e in p.edges if not getattr(e, "flex", False)]
        m = _material_de_la_pieza(aristas) if aristas else None
    except Exception:
        return None
    if m is None or m.is_empty or m.area <= 0:
        return None
    return m


def fraccion_mas_ancha_que(mat, espesor_m: float) -> float:
    """Parte del material donde entra un disco del diámetro `espesor_m`."""
    r = espesor_m / 2.0
    try:
        abierto = mat.buffer(-r, join_style=2).buffer(r, join_style=2)
    except Exception:
        return 1.0
    return float(abierto.area / mat.area) if not abierto.is_empty else 0.0


def ancho_de_tira(mat) -> float:
    """Ancho típico de una tira: 2·área/perímetro (exacto para una tira larga)."""
    per = mat.length
    return 2.0 * mat.area / per if per > 0 else 0.0


def piezas_mas_finas_que_la_placa(panels, scale_denom: float) -> Dict[str, Dict]:
    """{id: {"ancho_m", "por_caja", "vecinas"}} de las piezas más finas que la placa.

    `ancho_m` es el ancho del material en metros de edificio (el lado chico de la caja si
    la caja ya es fina; si no, el ancho típico de la tira). `vecinas` son los ids de las
    piezas en el mismo plano que la tocan (de mayor a menor), vacío si no hay.
    """
    limite = PLATE_THICKNESS_M * scale_denom
    out: Dict[str, Dict] = {}
    materiales: Dict[str, object] = {}

    def mat_de(p):
        if p.id not in materiales:
            materiales[p.id] = _material(p)
        return materiales[p.id]

    for p in panels:
        if not p.frame:
            continue
        chico = min(p.width_m, p.height_m)
        if chico < limite - 1e-9:
            out[p.id] = {"ancho_m": chico, "por_caja": True, "vecinas": []}
            continue
        m = mat_de(p)
        if m is None:
            continue
        if fraccion_mas_ancha_que(m, limite) < FRACCION_PLACA_MIN:
            out[p.id] = {"ancho_m": min(ancho_de_tira(m), chico), "por_caja": False,
                         "vecinas": []}
    if out:
        for p in panels:
            if p.id in out:
                out[p.id]["vecinas"] = _vecinas_en_su_placa(p, panels, limite / 2.0, mat_de)
    return out


def _marco(p):
    import numpy as np

    fr = getattr(p, "frame", None)
    if not fr:
        return None
    o, u, v, n = (
        np.array([fr[k]["x"], fr[k]["y"], fr[k]["z"]], dtype=float)
        for k in ("origin", "u_axis", "v_axis", "normal")
    )
    nn = np.linalg.norm(n)
    return o, u, v, (n / nn if nn > 0 else n)


def _vecinas_en_su_placa(p, panels, h: float, mat_de) -> List[str]:
    """Otras piezas en el MISMO plano (a menos de medio espesor) cuyo material toca al de
    `p` (a menos de medio espesor: lo que puede haber recortado un encuentro), de mayor a
    menor material."""
    from shapely.affinity import affine_transform

    mp_ = _marco(p)
    mat_p = mat_de(p)
    if mp_ is None or mat_p is None:
        return []
    op, up, vp, n_p = mp_
    d_p = float(op @ n_p)
    encontradas = []
    for q in panels:
        if q is p or q.category != p.category:
            continue
        mq = _marco(q)
        if mq is None:
            continue
        oq, uq, vq, nq = mq
        if abs(float(nq @ n_p)) < 0.999 or abs(float(oq @ n_p) - d_p) > h + 0.01:
            continue
        mat_q = mat_de(q)
        if mat_q is None:
            continue
        try:
            en_p = affine_transform(mat_q, [
                float(uq @ up), float(vq @ up), float(uq @ vp), float(vq @ vp),
                float((oq - op) @ up), float((oq - op) @ vp),
            ])
            if mat_p.distance(en_p) <= h:
                encontradas.append((-mat_q.area, q.id))
        except Exception:
            continue
    return [i for _a, i in sorted(encontradas)]

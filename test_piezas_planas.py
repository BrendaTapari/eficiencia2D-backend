"""
Toda pieza tiene que ser una PLACA PLANA: contorno 2D × espesor de la placa.

Origen
------
En el visor del modelo grande la escalera salía como una pieza "en serrucho" en 3D. Era
el marco de 5 cm del antepecho de la escalera (el archivo lo trae con otro material), que
quedó como pieza aparte: una tira en zigzag de 5 cm de ancho. A 1:100 la placa ocupa
30 cm de edificio, así que armada esa tira queda parada de canto y se ve como la superficie
de huellas y contrahuellas. El aviso de "pieza más fina que la placa" no la veía porque
miraba el rectángulo envolvente (3.9 × 2.5 m).

Lo que fija esta prueba
-----------------------
* Una tira más fina que la placa se avisa aunque su caja sea grande, y si toca en su
  mismo plano a otra pieza se ofrece cortarlas juntas. Una placa con ventanas no se avisa.
* Ninguna pieza se toca ni se descarta sola: decidir es del usuario.
"""

import pytest

ESCALAS = (50.0, 100.0)


def _pieza(pid, gid, puntos, huecos=(), z=0.0):
    """Pieza en el plano z = `z` (u = x, v = y), con su contorno y sus huecos."""
    from core.services.cutting_sheet import Edge2D, Panel
    from core.services.types import Vec2

    edges = []
    for anillo, hueco in [(puntos, False)] + [(h, True) for h in huecos]:
        for i in range(len(anillo)):
            a, b = anillo[i], anillo[(i + 1) % len(anillo)]
            edges.append(Edge2D(a=Vec2(*a), b=Vec2(*b), hole=hueco))
    xs = [p[0] for p in puntos]
    ys = [p[1] for p in puntos]
    return Panel(
        id=pid, group_name=pid, category="wall", floor_index=0,
        width_m=max(xs) - min(xs), height_m=max(ys) - min(ys), edges=edges,
        source_group_id=gid,
        frame={
            "origin": {"x": 0.0, "y": 0.0, "z": z},
            "u_axis": {"x": 1.0, "y": 0.0, "z": 0.0},
            "v_axis": {"x": 0.0, "y": 1.0, "z": 0.0},
            "normal": {"x": 0.0, "y": 0.0, "z": 1.0},
            "width_m": max(xs) - min(xs), "height_m": max(ys) - min(ys), "mirrored": False,
        },
    )


def _serrucho(n=8, huella=0.30, contrahuella=0.20, ancho=0.05):
    """Tira en zigzag de `ancho` siguiendo una escalera: el borde de un antepecho."""
    arriba, abajo = [], []
    for k in range(n):
        x0, y = k * huella, k * contrahuella
        arriba += [(x0, y + ancho), (x0 + huella - ancho, y + ancho)]
        abajo += [(x0 + ancho, y), (x0 + huella, y)]
        if k < n - 1:
            arriba += [(x0 + huella - ancho, y + contrahuella + ancho)]
            abajo += [(x0 + huella, y + contrahuella)]
    return abajo + list(reversed(arriba))


@pytest.mark.parametrize("escala", ESCALAS)
def test_una_tira_en_serrucho_se_avisa_aunque_su_caja_sea_grande(escala):
    from core.review_generate import _aviso_piezas_mas_finas_que_la_placa

    tira = _pieza("A2", 2, _serrucho())
    # El antepecho: la placa de abajo de la tira, en el mismo plano, tocándola.
    cuerpo = _pieza("A1", 1, [(0.30, -1.0), (2.40, -1.0), (2.40, 1.40), (0.30, 0.0)])
    assert min(tira.width_m, tira.height_m) > 0.003 * escala, "la caja de la tira es grande"
    aviso = _aviso_piezas_mas_finas_que_la_placa([cuerpo, tira], escala)
    assert aviso and "A2" in aviso, aviso
    assert "mismo plano que A1" in aviso, aviso
    assert "A1 (" not in aviso, "el antepecho es una placa: no se avisa"


@pytest.mark.parametrize("escala", ESCALAS)
def test_el_reporte_ofrece_cortar_la_tira_junto_con_su_placa(escala):
    from core.services.reporte_verificacion import construir_reporte

    tira = _pieza("A2", 2, _serrucho())
    cuerpo = _pieza("A1", 1, [(0.30, -1.0), (2.40, -1.0), (2.40, 1.40), (0.30, 0.0)])
    r = construir_reporte([cuerpo, tira], [], escala, categoria_por_grupo={1: "wall", 2: "wall"})
    finas = [p for p in r["problemas"] if p["tipo"] == "pieza_fina"]
    assert [p["piezas"] for p in finas] == [["A2"]]
    acciones = {a["tipo"]: a for a in finas[0]["acciones"]}
    assert acciones["fusionar"]["aplicar"] == {"merges": [[2, 1]]}
    assert "descartar" in acciones, "descartar sigue siendo una opción del usuario"
    assert r["piezas"]["A1"]["estado"] == "ok"


@pytest.mark.parametrize("escala", ESCALAS)
def test_una_tira_en_otro_plano_no_se_ofrece_fusionar(escala):
    from core.services.reporte_verificacion import construir_reporte

    tira = _pieza("A2", 2, _serrucho(), z=1.0)          # a 1 m del antepecho
    cuerpo = _pieza("A1", 1, [(0.30, -1.0), (2.40, -1.0), (2.40, 1.40), (0.30, 0.0)])
    r = construir_reporte([cuerpo, tira], [], escala)
    finas = [p for p in r["problemas"] if p["tipo"] == "pieza_fina"]
    assert len(finas) == 1
    assert "fusionar" not in [a["tipo"] for a in finas[0]["acciones"]]


@pytest.mark.parametrize("escala", ESCALAS)
def test_un_muro_con_ventanas_no_es_una_pieza_fina(escala):
    from core.review_generate import _aviso_piezas_mas_finas_que_la_placa

    ventanas = [[(1.0, 0.9), (2.5, 0.9), (2.5, 2.1), (1.0, 2.1)],
                [(3.5, 0.9), (5.0, 0.9), (5.0, 2.1), (3.5, 2.1)]]
    muro = _pieza("A1", 1, [(0, 0), (6.0, 0), (6.0, 2.7), (0, 2.7)], ventanas)
    assert _aviso_piezas_mas_finas_que_la_placa([muro], escala) is None

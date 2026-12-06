"""
Banco de pruebas del ENCAJE: que las piezas cortadas armen la maqueta sin luces ni choques.

Por qué existe
--------------
Es el criterio de aceptación de todo el pipeline de encastres. Se construyen modelos
sintéticos cuyo resultado correcto se calcula a mano, y se afirma sobre la maqueta ARMADA,
no sobre números intermedios. Un intento anterior de verificar el ensamble se validó de
forma superficial (se comprobó que el centro de cada pieza cayera en su plano, lo que no
valida la orientación dentro del plano) y se entregó un chequeo que daba "todo bien" con
piezas visiblemente superpuestas.

El invariante que se afirma
---------------------------
Cada placa es un rectángulo de `PLATE_THICKNESS` centrado en el plano medio de su grupo.
Dos placas que se topan encajan si el borde de una cae sobre la CARA de la otra:

    distancia(borde de A, plano medio de B) == espesor_placa / 2

Es un invariante GEOMÉTRICO, y por eso vale en todas las escalas. El largo en milímetros,
en cambio, NO es proporcional entre escalas: la placa mide 3 mm siempre mientras el muro
del modelo se achica. Con un muro de 20 cm y 8 m de largo:

    1:20  -> bruto 400.00mm, recorte 6.50mm, final 393.50mm
    1:100 -> bruto  80.00mm, recorte 2.50mm, final  77.50mm

Afirmar "mismo largo en mm" sería incorrecto; se afirma la distancia al plano vecino.
"""

import math

import pytest

from core.pipeline import parse_pipeline
from core.review_generate import _decompose
from core.services.assembly_adjuster import compute_adjustments, yield_by_pair
from core.services.assembly_verify import verificar_ensamble
from core.services.cutting_sheet import (
    Edge2D,
    Vec2,
    orient_group_normals_outward,
    project_faces_to_2d,
)
from core.services.obj_parser import parse_obj
from core.services.plate_intersect import group_plane, mid_plane_offset, pair_key
from core.services.types import PipelineOptions, Vec3, dot, normalize

# Espesor físico de la placa de MDF, en metros de plancha.
PLATE_THICKNESS_M = 0.003
# Tolerancia de las afirmaciones, en milímetros de plancha. Del orden del kerf del láser y
# de la variación del propio MDF: es lo que se puede sostener en producción. Perseguir
# centésimas marcaría en rojo desvíos que en la pieza real no son medibles.
TOL_MM = 0.2

ESCALAS = (20.0, 50.0, 100.0, 200.0)


# ---------------------------------------------------------------------------
# Construcción de modelos sintéticos
# ---------------------------------------------------------------------------


class _ObjBuilder:
    """Arma un OBJ en memoria a partir de cajas, soldando vértices repetidos."""

    def __init__(self):
        self._vmap = {}
        self._verts = []
        self._faces = []

    def _vid(self, p):
        key = tuple(round(c, 6) for c in p)
        if key not in self._vmap:
            self._vmap[key] = len(self._verts) + 1
            self._verts.append(key)
        return self._vmap[key]

    def quad(self, a, b, c, d):
        self.poligono([a, b, c, d])

    def poligono(self, pts):
        self._faces.append(tuple(self._vid(p) for p in pts))

    def box(self, x0, x1, y0, y1, z0, z1):
        """Caja sólida: seis caras. Representa un muro o losa con espesor real."""
        self.quad((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0))
        self.quad((x0, y0, z1), (x0, y1, z1), (x1, y1, z1), (x1, y0, z1))
        self.quad((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1))
        self.quad((x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0))
        self.quad((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1))
        self.quad((x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0))

    def muro(self, x0, z0, x1, z1, t, y0, y1):
        """Muro sólido a lo largo del eje (x0,z0)→(x1,z1), espesor `t`, altura y0..y1.

        `box` sólo construye cajas paralelas a los ejes, así que no puede representar una
        unión OBLICUA. Esto sí: el muro se centra sobre su eje, de modo que su plano medio
        es exactamente ese segmento.
        """
        dx, dz = x1 - x0, z1 - z0
        largo = math.hypot(dx, dz)
        ux, uz = dx / largo, dz / largo
        nx, nz = -uz, ux          # normal en planta
        h = t / 2.0
        planta = [
            (x0 + nx * h, z0 + nz * h),
            (x1 + nx * h, z1 + nz * h),
            (x1 - nx * h, z1 - nz * h),
            (x0 - nx * h, z0 - nz * h),
        ]
        self.prisma(planta, y0, y1)

    def losa_inclinada(self, x0, x1, z0, y0, z1, y1, t):
        """Placa inclinada: sección en el plano (z,y) de (z0,y0) a (z1,y1), espesor `t`,
        extruida en X de x0 a x1. `prisma` sólo extruye en vertical, así que no puede
        representar un faldón de techo."""
        dz, dy = z1 - z0, y1 - y0
        L = math.hypot(dz, dy)
        uz, uy = dz / L, dy / L
        mz, my = -uy, uz          # normal de la sección
        h = t / 2.0
        sec = [
            (z0 + mz * h, y0 + my * h), (z1 + mz * h, y1 + my * h),
            (z1 - mz * h, y1 - my * h), (z0 - mz * h, y0 - my * h),
        ]
        a = [(x0, y, z) for (z, y) in sec]
        b = [(x1, y, z) for (z, y) in sec]
        for i in range(4):
            j = (i + 1) % 4
            self.quad(a[i], a[j], b[j], b[i])
        self.quad(*reversed(a))
        self.quad(*b)

    def prisma(self, planta, y0, y1):
        """Extruye un polígono en planta [(x,z), ...] entre las alturas y0 e y1."""
        n = len(planta)
        bajo = [(x, y0, z) for (x, z) in planta]
        alto = [(x, y1, z) for (x, z) in planta]
        for i in range(n):
            j = (i + 1) % n
            self.quad(bajo[i], bajo[j], alto[j], alto[i])
        self.poligono(list(reversed(bajo)))
        self.poligono(alto)

    def text(self) -> str:
        lines = [f"v {x} {y} {z}" for (x, y, z) in self._verts]
        lines += [f"f {' '.join(map(str, f))}" for f in self._faces]
        return "\n".join(lines)


def _procesar(obj_text: str, scale_denom: float, wall_wall_decisions=None):
    """Corre el pipeline completo y devuelve (work, paneles, grupos por id)."""
    parsed = parse_obj(obj_text)
    # Los modelos de este banco están escritos con Y hacia ARRIBA. Sin forzar el eje,
    # `detect_up_axis` los leía como Z-up y el pipeline intercambiaba Y y Z: la esquina
    # en L pasaba a ser "losa horizontal + muro vertical", el grupo que cedía era la
    # tapa en L de los extremos (bbox 8x6) y la medición no significaba nada. El eje se
    # fija acá para que el modelo sintético sea lo que dice ser; en producción se sigue
    # autodetectando.
    p1 = parse_pipeline("sintetico.obj", parsed["faces"], parsed["warnings"], force_axis="Y")
    opts = PipelineOptions(
        scale_denom=scale_denom, paper="A4", min_area_m2=1.0, sheet_config=None
    )
    work, walls, floors, plate_joints = _decompose(
        p1, opts, None, wall_wall_decisions, None, None
    )
    grupos = {g.id: g for g in work.groups}
    return work, walls + floors, grupos, plate_joints


def _decisiones(work, forzar=None):
    """`pair_key(a,b) -> grupo que cede`, tal como lo ve el recorte."""
    return yield_by_pair(
        compute_adjustments(work.joints, work.groups, forzar, work.faces)
    )


def _forzar_lo_contrario(work):
    """`joint_index -> el muro CONTRARIO al que el sistema sugiere`.

    Simula al usuario cambiando la decisión en el selector del visor 3D.
    """
    res = compute_adjustments(work.joints, work.groups, None, work.faces)
    forz = {}
    for ww in res.wall_wall_joints:
        if ww.suggested_yield_group_id is None:
            continue
        forz[ww.joint_index] = (
            ww.group_b if ww.suggested_yield_group_id == ww.group_a else ww.group_a
        )
    return forz


# ---------------------------------------------------------------------------
# Medición sobre la maqueta ARMADA
# ---------------------------------------------------------------------------


def _plano_medio(grupo, faces):
    """Plano medio del grupo: (normal unitaria, offset). Es donde va la placa."""
    n = grupo.representative_normal
    ln = math.sqrt(n.x * n.x + n.y * n.y + n.z * n.z)
    n = type(n)(n.x / ln, n.y / ln, n.z / ln)
    vals = [
        n.x * v.x + n.y * v.y + n.z * v.z
        for fi in grupo.face_indices
        if 0 <= fi < len(faces)
        for v in faces[fi].vertices
    ]
    # Punto medio entre las dos pieles, NO el promedio de vértices: el promedio se sesga
    # hacia la piel más teselada y no cae en el plano medio (0.0667 en vez de 0.100 en un
    # muro de 20cm). La placa va en el plano medio geométrico.
    return n, ((min(vals) + max(vals)) / 2.0 if vals else 0.0)


def _extremos_a_lo_largo(panel, grupo, faces, direccion):
    """Posiciones (min, max) del panel FINAL proyectadas sobre `direccion`, en metros
    de edificio. Reconstruye el largo ya recortado a partir del ancho del panel."""
    oriented = orient_group_normals_outward([grupo])
    res = project_faces_to_2d(
        [faces[i] for i in grupo.face_indices if i < len(faces)],
        oriented.get(grupo.id, grupo.representative_normal),
        "Y",
    )
    if res is None:
        return None
    # El eje u del panel, expresado sobre `direccion`.
    sgn = dot(res.u_axis, direccion)
    if abs(sgn) < 0.5:
        return None
    # Extremos del panel BRUTO, expresados sobre `direccion`. El eje u del panel puede
    # quedar ANTIPARALELO a esa dirección (la normal canónica se decide por el centroide
    # y puede invertirse), y en ese caso hay que dar vuelta el intervalo: sin esto se
    # comparaba contra el extremo equivocado y la medición daba el largo entero de la
    # pieza (78.9mm donde se esperaban 1.5mm).
    lo_u = res.origin_u
    hi_u = res.origin_u + res.width_m
    if sgn >= 0:
        bruto_lo, bruto_hi = lo_u, hi_u
    else:
        bruto_lo, bruto_hi = -hi_u, -lo_u
    # El panel final es más corto: el recorte salió de uno de los extremos.
    recorte = res.width_m - panel.width_m
    return bruto_lo, bruto_hi, recorte, sgn


def _ocupa(panel, direccion):
    """Intervalo que ocupa la pieza FINAL sobre `direccion`, LEÍDO de su marco 3D.

    Es la diferencia entre verificar el TAMAÑO y verificar la POSICIÓN. Reconstruir el
    borde a partir de la proyección y del recorte —que es lo que hacía este banco— da por
    sentado de qué extremo salió el material, así que no puede detectar que el código lo
    saque del otro. Y eso pasó: las dos ramas del clip lateral estaban invertidas, la
    pieza salía con el largo correcto y corrida el recorte entero, y los 41 casos pasaban
    en verde. Acá se lee dónde quedó la pieza y se compara contra el mundo.
    """
    m = panel.frame
    assert m is not None, f"la pieza {panel.id} no trae marco 3D"
    o, u, v = m["origin"], m["u_axis"], m["v_axis"]
    proy = [
        direccion.x * (o["x"] + a * u["x"] + b * v["x"])
        + direccion.y * (o["y"] + a * u["y"] + b * v["y"])
        + direccion.z * (o["z"] + a * u["z"] + b * v["z"])
        for a, b in ((0.0, 0.0), (m["width_m"], 0.0),
                     (m["width_m"], m["height_m"]), (0.0, m["height_m"]))
    ]
    return min(proy), max(proy)


def _borde_contra(panel, otro, faces):
    """Distancia del borde de `panel` al plano medio de `otro`, sobre la posición REAL."""
    n = normalize(otro.representative_normal)
    d = mid_plane_offset(otro, faces, n)
    lo, hi = _ocupa(panel, n)
    borde = lo if abs(lo - d) < abs(hi - d) else hi
    return abs(borde - d)


# ---------------------------------------------------------------------------
# Casos
# ---------------------------------------------------------------------------


def _modelo_esquina_L(t=0.20, largo=8.0, alto=3.0, fondo=6.0):
    """Dos muros sólidos que forman una esquina en L.

    Muro A corre en X, ocupa z ∈ [0, t]  -> su plano medio es z = t/2
    Muro B corre en Z, ocupa x ∈ [0, t]  -> su plano medio es x = t/2

    El extremo de A llega a x = 0, o sea que SOBRESALE t/2 del plano medio de B.
    Para encajar, el borde de A debe quedar a espesor_placa/2 de ese plano.
    """
    b = _ObjBuilder()
    b.box(0.0, largo, 0.0, alto, 0.0, t)      # muro A
    b.box(0.0, t, 0.0, alto, 0.0, fondo)      # muro B
    return b.text()


@pytest.mark.parametrize("scale", ESCALAS)
def test_esquina_L_borde_cae_sobre_la_cara_vecina(scale):
    """El borde del muro que cede debe apoyar sobre la CARA de la placa vecina.

    Es el invariante central: se cumple en toda escala aunque el largo en mm cambie.
    """
    t = 0.20
    work, paneles, grupos, _ = _procesar(_modelo_esquina_L(t=t), scale)

    placa_m = PLATE_THICKNESS_M * scale  # espesor de placa en metros de EDIFICIO
    objetivo_m = placa_m / 2.0           # el borde va a media placa del plano medio

    # Se busca la junta muro-muro y se mide el muro que cede.
    assert work.wall_wall_joints, "no se detectó la unión de la esquina"
    ww = work.wall_wall_joints[0]
    assert ww.yield_group_id is not None, "la junta quedó sin resolver"

    cede = grupos[ww.yield_group_id]
    otro = grupos[ww.group_b if ww.yield_group_id == ww.group_a else ww.group_a]
    panel = next(p for p in paneles if p.source_group_id == cede.id)

    # Distancia del borde recortado al plano medio del vecino, medida sobre la POSICIÓN
    # real de la pieza. Antes se reconstruía a partir de la proyección y del recorte,
    # asumiendo de qué extremo había salido el material: por eso este mismo caso pasaba
    # en verde con las ramas del clip invertidas.
    distancia_mm = _borde_contra(panel, otro, work.faces) / scale * 1000.0
    objetivo_mm = objetivo_m / scale * 1000.0  # == PLATE_THICKNESS_M/2 * 1000 == 1.5

    assert objetivo_mm == pytest.approx(1.5, abs=1e-9)
    assert distancia_mm == pytest.approx(objetivo_mm, abs=TOL_MM), (
        f"1:{scale:.0f} el borde quedó a {distancia_mm:.3f}mm del plano medio vecino, "
        f"y debía quedar a {objetivo_mm:.3f}mm "
        f"(diferencia {distancia_mm - objetivo_mm:+.3f}mm en la pieza real)"
    )

    # Y que el material se haya sacado del extremo CORRECTO: la pieza tiene que seguir
    # llegando a su extremo libre, no haberse corrido entera.
    n_otro = normalize(otro.representative_normal)
    lo_f, hi_f = _ocupa(panel, n_otro)
    proy_bruto = [
        dot(n_otro, v)
        for fi in cede.face_indices
        if 0 <= fi < len(work.faces)
        for v in work.faces[fi].vertices
    ]
    d_otro = mid_plane_offset(otro, work.faces, n_otro)
    lejano_bruto = max(proy_bruto) if abs(max(proy_bruto) - d_otro) > abs(min(proy_bruto) - d_otro) else min(proy_bruto)
    lejano_final = hi_f if abs(hi_f - d_otro) > abs(lo_f - d_otro) else lo_f
    assert lejano_final == pytest.approx(lejano_bruto, abs=1e-6), (
        f"1:{scale:.0f} el extremo LIBRE de la pieza se movió de {lejano_bruto:.4f} a "
        f"{lejano_final:.4f}: el recorte salió del extremo equivocado"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_esquina_L_la_cierran_las_dos_piezas(scale):
    """Los DOS bordes de una esquina caen a media placa del plano medio del vecino.

    Una esquina la cierran las dos piezas, no una:
      - la que CEDE va a la cara INTERIOR de su vecina   (plano medio − media placa)
      - la que PASA va a la cara EXTERIOR de la que cede (plano medio + media placa)

    Antes sólo se ajustaba la que cede, y este test afirmaba justamente eso ("sólo una se
    acorta"). Era el contrato equivocado: el muro pasante se quedaba con el largo que le
    dio el modelo, que llega hasta la piel del muro macizo. A escalas gruesas eso queda
    CORTO —a 1:100 media placa son 15 cm de edificio y el muro asoma 1 cm— y la pieza
    salía de eje a eje de su vecina. Ése es el único largo que no arma de ninguna de las
    dos formas: le sobran 3 mm para entrar ENTRE las vecinas y le faltan 2.8 para pasarles
    POR ENCIMA. Medido con la regla sobre el DXF de un modelo real: una pieza que debía
    medir 69 mm medía 72.

    Que la que pasa tenga que CRECER no es un caso raro: es lo normal apenas la escala se
    hace gruesa. En este mismo modelo el muro pasante mide 5.93 m a 1:20 y 6.20 m a 1:200.

    Quién hace cuál sale de la decisión de la junta —del usuario cuando eligió en el
    visor—, no de una convención fija. Si la decisión se invierte, los dos ajustes se
    invierten con ella; eso lo cubre
    `test_la_decision_del_usuario_invierte_los_dos_ajustes`.
    """
    work, paneles, grupos, _ = _procesar(_modelo_esquina_L(), scale)
    ww = work.wall_wall_joints[0]
    assert ww.yield_group_id is not None, "la junta quedó sin resolver"
    media_mm = PLATE_THICKNESS_M * scale / 2.0 / scale * 1000.0   # = 1.5 mm de plancha

    for gid in (ww.group_a, ww.group_b):
        d_mm = _borde_mas_cercano_al_plano(
            work, paneles, grupos, gid, ww.group_b if gid == ww.group_a else ww.group_a
        )
        assert d_mm is not None, f"no se pudo medir el grupo {gid}"
        rol = "cede" if gid == ww.yield_group_id else "pasa"
        assert abs(abs(d_mm) / scale * 1000.0 - media_mm) <= TOL_MM, (
            f"1:{scale:.0f} el muro que {rol} (grupo {gid}) tiene el borde a "
            f"{abs(d_mm) / scale * 1000.0:.2f} mm de plancha del plano medio de su vecina "
            f"y debía estar a {media_mm:.2f} (media placa). La esquina no cierra."
        )


def _borde_mas_cercano_al_plano(work, paneles, grupos, gid, otro_gid):
    """Distancia con signo del borde más cercano de `gid` al plano medio de `otro_gid`."""
    from core.services.plate_intersect import mid_plane_offset

    p = next((x for x in paneles if x.source_group_id == gid), None)
    if p is None or not p.frame:
        return None
    otro = grupos[otro_gid]
    n = normalize(otro.representative_normal)
    d = mid_plane_offset(otro, work.faces, n)
    m = p.frame
    o = Vec3(m["origin"]["x"], m["origin"]["y"], m["origin"]["z"])
    u = Vec3(m["u_axis"]["x"], m["u_axis"]["y"], m["u_axis"]["z"])
    ds = [
        dot(Vec3(o.x + u.x * uu, o.y + u.y * uu, o.z + u.z * uu), n) - d
        for uu in (0.0, m["width_m"])
    ]
    return min(ds, key=abs)


@pytest.mark.parametrize("scale", ESCALAS)
def test_ranura_tiene_el_ancho_de_la_placa(scale):
    """La ranura debe medir lo que la placa que la atraviesa (3mm), más el kerf.

    Hoy sale del espesor del MODELO sin escalar: a 1:100 da 2mm para una placa de 3mm
    (no entra) y con malla sin espesor da 0 (no hay ranura).
    """
    # Cruce en X: un muro atraviesa a otro por el medio de ambos.
    b = _ObjBuilder()
    t = 0.20
    b.box(-4.0, 4.0, 0.0, 3.0, 0.0, t)       # muro que corre en X
    b.box(-0.1, 0.1, 0.0, 3.0, -3.0, 3.0)    # muro que corre en Z, lo cruza al medio
    work, paneles, grupos, plate_joints = _procesar(b.text(), scale)

    assert plate_joints, "no se generó ninguna ranura para el cruce en X"
    # PlateJoint.width está en metros de PLANCHA: es el material real, no una cota
    # del edificio, así que no depende de la escala.
    for pj in plate_joints:
        ancho_mm = pj.width * 1000.0
        assert ancho_mm == pytest.approx(3.0, abs=0.2), (
            f"1:{scale:.0f} ranura de {ancho_mm:.2f}mm para una placa de 3.00mm"
        )


@pytest.mark.parametrize("scale", ESCALAS)
def test_muro_sobre_losa_apoya_en_la_cara_de_la_placa(scale):
    """La base del muro debe apoyar sobre la CARA de la placa de piso.

    O sea a media placa del PLANO MEDIO de la losa, que es el mismo invariante
    geométrico de la esquina en L. La versión anterior afirmaba "se acorta 1.5 mm en
    toda escala", y eso era falso por la misma razón que ya se había corregido para los
    muros: la losa del modelo tiene 25 cm de canto y su placa se centra en el plano
    medio, así que la cara superior de la placa cae en 0.125 + media_placa, que se mueve
    con la escala. Números reales de este modelo:

        1:20  -> el muro llega 4.75 mm CORTO  -> se ALARGA hasta la cara
        1:50  -> llega 1.00 mm corto           -> se alarga
        1:100 -> sobra 0.25 mm                 -> se recorta
        1:200 -> sobra 0.87 mm                 -> se recorta

    Los cuatro casos se afirman igual, y ésa es la novedad. Antes, cuando la pieza ya
    llegaba corta se la dejaba como estaba —`clip_panel_at_u` sabe cortar y no agrandar—
    y quedaba una luz del tamaño de lo que le faltaba. Desde que el recorte lo ejecuta el
    motor booleano, alargar es la misma operación con el objetivo del otro lado del borde:
    resta si sobra, unión si falta. No hay dos ramas que afirmar.
    """
    # El muro va INSETADO respecto del borde de la losa. Si comparten plano lateral, el
    # clasificador fusiona la cara de la losa con la del muro en un solo grupo coplanar
    # que abarca toda la altura: ese grupo ATRAVIESA el entrepiso en vez de apoyarse en
    # él, y el test terminaba midiendo un caso distinto del que nombra.
    b = _ObjBuilder()
    b.box(0.0, 8.0, 0.0, 0.25, 0.0, 6.0)          # losa de 25cm de canto
    b.box(1.0, 7.0, 0.25, 3.25, 2.0, 2.20)        # muro encima, sin tocar los bordes
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    for panel in paneles:
        g = grupos[panel.source_group_id]
        if g.category != "wall":
            continue
        # Sólo el muro que este test construye (arranca en la cara superior de la losa).
        # El canto de la losa también se clasifica como muro y no es lo que se mide acá.
        if g.min_y is None or abs(g.min_y - 0.25) > 0.02:
            continue
        oriented = orient_group_normals_outward([g])
        res = project_faces_to_2d(
            [work.faces[i] for i in g.face_indices if i < len(work.faces)],
            oriented.get(g.id, g.representative_normal),
            "Y",
        )
        if res is None:
            continue
        recorte_m = res.height_m - panel.height_m
        media_placa_m = PLATE_THICKNESS_M * scale / 2.0
        plano_medio_losa = 0.125          # losa y=0..0.25
        base_bruta = 0.25                 # base del muro en el modelo
        necesario = (plano_medio_losa + media_placa_m) - base_bruta

        base_final = base_bruta + recorte_m
        distancia_mm = (base_final - plano_medio_losa) / scale * 1000.0
        assert distancia_mm == pytest.approx(1.5, abs=TOL_MM), (
            f"1:{scale:.0f} la base del muro quedó a {distancia_mm:.2f}mm del plano medio "
            f"de la losa y debía quedar a 1.50mm (media placa)"
        )


# ---------------------------------------------------------------------------
# Coherencia entre el RECORTE y la RANURA
#
# Eran dos decisiones independientes: `compute_adjustments` elegía quién se acorta y
# `resolve_plate_joints` volvía a elegir, por su cuenta, quién recibe la ranura — con
# `topo_info=None`, con los espesores crudos y sin ver la decisión del usuario. En un
# modelo real se contradecían en 7 de 15 pares: se quitaba material de una placa y se
# abría la ranura en la otra. Ése era el fallo del par 255/261 en la maqueta física.
# ---------------------------------------------------------------------------


def _modelo_cruce_en_extremo(t=0.20, largo=8.0, alto=3.0, fondo=3.0):
    """Un muro pasa DE LARGO por el extremo de otro: hay tope Y hay ranura.

    Es la geometría del par 255/261. El muro B atraviesa el plano de A (por eso se genera
    ranura) pero lo hace en el EXTREMO de A (por eso A tiene decisión de recorte). Un
    simple tope en T no sirve para este caso: sin penetración no hay ranura que comparar.
    """
    b = _ObjBuilder()
    b.box(0.0, largo, 0.0, alto, 0.0, t)          # A corre en X
    b.box(0.0, t, 0.0, alto, -fondo, fondo)       # B corre en Z y cruza el extremo de A
    return b.text()


@pytest.mark.parametrize("scale", ESCALAS)
def test_una_junta_nunca_lleva_tope_Y_ranura(scale):
    """Los dos mecanismos son EXCLUYENTES: si un tope resolvió la junta, no va ranura.

    Es la forma fuerte de la garantía que antes se pedía más débil ("que el recorte y la
    ranura elijan la misma placa"). Podían contradecirse porque cada uno decidía por su
    cuenta; se contradecían en 7 de 15 pares de un modelo real, y ése era el fallo del par
    255/261. Ahora directamente no pueden coexistir sobre la misma junta: acortar una
    placa alcanza, y abrir además una ranura sólo debilita la pieza y deja un agujero.

    Se prueba también con el usuario forzando la decisión contraria, porque la ranura
    ignoraba `wall_wall_decisions` por completo: la elección movía el recorte y dejaba la
    ranura donde estaba.
    """
    obj = _modelo_cruce_en_extremo()
    work_auto, _, _, _ = _procesar(obj, scale)

    for etiqueta, decisiones in (("automático", None),
                                 ("usuario elige lo contrario", _forzar_lo_contrario(work_auto))):
        work, _, _, plate_joints = _procesar(obj, scale, wall_wall_decisions=decisiones)
        ceden = _decisiones(work, decisiones)
        for pj in plate_joints:
            k = pair_key(pj.cutter_id, pj.cut_id)
            assert k not in ceden, (
                f"1:{scale:.0f} ({etiqueta}) el par {k} tiene tope —cede g{ceden.get(k)}— "
                f"y además ranura en g{pj.cut_id}: se le quita material dos veces"
            )
        assert ceden, f"1:{scale:.0f} ({etiqueta}) el modelo no resolvió ninguna junta"


def test_una_decision_que_apunta_a_otra_junta_no_recorta_un_muro_ajeno():
    """El índice de junta es POSICIONAL: si se desfasa, la decisión no puede aplicarse.

    `detect_joints` reconstruye la lista entera de juntas en cada edición (fusión,
    división, cambio de eje o de área mínima), y las decisiones del usuario viajan como
    `{índice de junta -> grupo que cede}`. Si el usuario elige y después edita, el índice
    guardado pasa a nombrar OTRA junta.

    El daño era doble y mudo. `other_group_id` se calculaba con
    `g_b.id if decision == g_a.id else g_a.id`: cuando la decisión nombraba un grupo que
    no participa de la junta, caía en la rama `else` y se recortaba ESE muro ajeno contra
    `g_a`, mientras la junta que el usuario había resuelto se quedaba sin recorte. O sea,
    aparecía un recorte donde nadie lo pidió y faltaba donde sí.

    Acá se simula el desfasaje nombrando un grupo real del modelo que no pertenece a la
    junta apuntada. La decisión tiene que descartarse y avisarse, no aplicarse torcida.
    """
    obj = _modelo_cruce_en_extremo()
    work, _, grupos, _ = _procesar(obj, 50.0)

    base = compute_adjustments(work.joints, work.groups, None, work.faces)
    juntas = [ww for ww in base.wall_wall_joints if ww.suggested_yield_group_id is not None]
    assert juntas, "el modelo no produjo ninguna junta pared-pared resuelta"
    ww = juntas[0]

    ajeno = next(
        (gid for gid in grupos if gid not in (ww.group_a, ww.group_b)), None
    )
    assert ajeno is not None, "el modelo no tiene un tercer grupo con el que probar"

    res = compute_adjustments(
        work.joints, work.groups, {ww.joint_index: ajeno}, work.faces
    )

    assert res.decisiones_ignoradas, (
        "la decisión apuntaba a un grupo que no participa de la junta y se aplicó igual, "
        "sin avisar"
    )
    # Y sobre todo: no se recortó el muro ajeno por culpa de esa decisión.
    culpables = [
        a for a in res.adjustments
        if a.group_id == ajeno and a.joint_index == ww.joint_index
    ]
    assert not culpables, (
        f"se recortó el grupo {ajeno}, que no participa de la junta {ww.joint_index} "
        f"({ww.group_a}/{ww.group_b}), por una decisión desfasada"
    )
    # La junta sigue resuelta: se cae en la sugerencia automática, no queda en el aire.
    resuelta = next(
        w for w in res.wall_wall_joints if w.joint_index == ww.joint_index
    )
    assert resuelta.yield_group_id in (ww.group_a, ww.group_b), (
        "al descartar la decisión la junta quedó sin resolver"
    )


def test_el_plano_de_la_ranura_es_el_mismo_que_el_del_recorte():
    """`group_plane` (ranura) y `_mid_plane_offset` (recorte) deben dar el MISMO plano.

    Uno promediaba los vértices y el otro tomaba el punto medio entre pieles. El promedio
    se sesga hacia la piel más teselada, así que la ranura se ubicaba en un plano y el
    recorte se medía contra otro. Acá una piel está subdividida en 4 y la otra no, que es
    lo que pasa en un modelo real con aberturas.
    """
    b = _ObjBuilder()
    largo, alto, t = 8.0, 3.0, 0.20
    # Piel z=t subdividida en 4 tramos; piel z=0 de una sola pieza.
    for i in range(4):
        xa = largo * i / 4.0
        xb = largo * (i + 1) / 4.0
        b.quad((xa, 0.0, t), (xa, alto, t), (xb, alto, t), (xb, 0.0, t))
    b.quad((0.0, 0.0, 0.0), (largo, 0.0, 0.0), (largo, alto, 0.0), (0.0, alto, 0.0))
    # Cantos, para que el grupo tenga volumen cerrado.
    b.quad((0.0, 0.0, 0.0), (0.0, alto, 0.0), (0.0, alto, t), (0.0, 0.0, t))
    b.quad((largo, 0.0, 0.0), (largo, 0.0, t), (largo, alto, t), (largo, alto, 0.0))

    work, _, grupos, _ = _procesar(b.text(), 50.0)

    revisados = 0
    for g in grupos.values():
        if g.category == "discard":
            continue
        n, d_ranura = group_plane(g, work.faces)
        d_recorte = mid_plane_offset(g, work.faces, normalize(g.representative_normal))
        assert d_ranura == pytest.approx(d_recorte, abs=1e-9), (
            f"grupo {g.id}: la ranura se ubica en {d_ranura:.4f} y el recorte se mide "
            f"contra {d_recorte:.4f}"
        )
        # Y que el test muerda: sobre esta malla el promedio SÍ difiere del punto medio.
        proy = [
            dot(n, v)
            for fi in g.face_indices
            if 0 <= fi < len(work.faces)
            for v in work.faces[fi].vertices
        ]
        if proy and (max(proy) - min(proy)) > 0.01:
            promedio = sum(proy) / len(proy)
            assert abs(promedio - d_recorte) > 1e-6, (
                "la malla de prueba quedó simétrica: el caso no distingue promedio de "
                "punto medio y no prueba nada"
            )
            revisados += 1
    assert revisados, "ningún grupo con espesor: el caso no ejercita el sesgo"


# ---------------------------------------------------------------------------
# Uniones oblicuas
# ---------------------------------------------------------------------------


def _distancia_borde_a_plano_vecino(panel, grupo, otro, faces):
    """Distancia del borde recortado de `panel` al plano medio de `otro`, en metros.

    Sirve para cualquier ángulo: el recorte se mide a lo largo del eje `u` del panel, y
    acá se lo proyecta sobre la normal del vecino. `_extremos_a_lo_largo` da por sentado
    que `u` es paralelo a esa normal, cosa que sólo vale a 90°.
    """
    oriented = orient_group_normals_outward([grupo])
    res = project_faces_to_2d(
        [faces[i] for i in grupo.face_indices if i < len(faces)],
        oriented.get(grupo.id, grupo.representative_normal),
        "Y",
    )
    if res is None:
        return None
    n = normalize(otro.representative_normal)
    su = dot(res.u_axis, n)
    if abs(su) < 1e-6:
        return None
    d_otro = mid_plane_offset(otro, faces, n)
    proy = [
        dot(n, v)
        for fi in grupo.face_indices
        if 0 <= fi < len(faces)
        for v in faces[fi].vertices
    ]
    if not proy:
        return None
    lo, hi = min(proy), max(proy)
    borde = lo if abs(lo - d_otro) < abs(hi - d_otro) else hi
    # El recorte se hace sobre `u`; lo que se aleja del plano vecino es su proyección.
    desplazamiento = (res.width_m - panel.width_m) * abs(su)
    borde_final = borde + desplazamiento if borde < d_otro else borde - desplazamiento
    return abs(borde_final - d_otro)


def _inter_rectas(p0, u0, p1, u1):
    """Intersección de dos rectas dadas por punto + dirección, en planta."""
    det = u0[0] * (-u1[1]) - u0[1] * (-u1[0])
    if abs(det) < 1e-12:
        return None
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    s = (dx * (-u1[1]) - dz * (-u1[0])) / det
    return (p0[0] + s * u0[0], p0[1] + s * u0[1])


def _planta_mitrada(eje, t):
    """Contorno en planta de una polilínea de muros de espesor `t`, a inglete.

    Dos muros oblicuos modelados como cajas sueltas NO comparten vértices, y entonces
    ninguno de los dos detectores los une: el topológico exige arista compartida, y
    `detect_contact_joints` compara VÉRTICES contra triángulos con una tolerancia de 2 cm
    — en una esquina de muros de 20 cm a 45° los vértices quedan a ~7 cm. Un modelo real
    trae la esquina resuelta a inglete, que es lo que se construye acá.
    """
    h = t / 2.0
    dirs = []
    for i in range(len(eje) - 1):
        dx, dz = eje[i + 1][0] - eje[i][0], eje[i + 1][1] - eje[i][1]
        L = math.hypot(dx, dz)
        dirs.append((dx / L, dz / L))

    def lado(signo):
        pts = []
        offs = [
            ((eje[i][0] - dirs[i][1] * h * signo, eje[i][1] + dirs[i][0] * h * signo), dirs[i])
            for i in range(len(dirs))
        ]
        pts.append(offs[0][0])
        for i in range(len(offs) - 1):
            p = _inter_rectas(offs[i][0], offs[i][1], offs[i + 1][0], offs[i + 1][1])
            pts.append(p if p else offs[i][0])
        p_ult, u_ult = offs[-1]
        pts.append((p_ult[0] + u_ult[0] * _largo(eje, -1), p_ult[1] + u_ult[1] * _largo(eje, -1)))
        return pts

    return lado(+1) + list(reversed(lado(-1)))


def _largo(eje, i):
    a, b = eje[i - 1], eje[i]
    return math.hypot(b[0] - a[0], b[1] - a[1])


@pytest.mark.parametrize("scale", ESCALAS)
def test_esquina_oblicua_a_45_grados(scale):
    """En una unión a 45° el borde también debe apoyar sobre la cara del vecino.

    `oblique_trim_factor` estira el recorte por 1/sen(θ) porque la placa vecina se
    interpone a lo largo de más recorrido del muro que cede. No había ni un caso oblicuo
    en el banco: todos los modelos eran ortogonales. COBERTURA NUEVA, no regresión: la
    fórmula ya era correcta y este caso también pasa con el código anterior.
    """
    t = 0.20
    a = 6.0 / math.sqrt(2.0)
    eje = [(0.0, 0.0), (8.0, 0.0), (8.0 + a, a)]   # tramo en X + tramo a 45°
    b = _ObjBuilder()
    b.prisma(_planta_mitrada(eje, t), 0.0, 3.0)
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    assert work.wall_wall_joints, "no se detectó la unión oblicua"
    ww = next((j for j in work.wall_wall_joints if j.yield_group_id is not None), None)
    assert ww is not None, "la unión oblicua quedó sin resolver"

    cede = grupos[ww.yield_group_id]
    otro = grupos[ww.group_b if ww.yield_group_id == ww.group_a else ww.group_a]
    panel = next(p for p in paneles if p.source_group_id == cede.id)

    d = _distancia_borde_a_plano_vecino(panel, cede, otro, work.faces)
    assert d is not None, "no se pudo medir el borde contra el plano del vecino"
    distancia_mm = d / scale * 1000.0
    assert distancia_mm == pytest.approx(1.5, abs=TOL_MM), (
        f"1:{scale:.0f} en la esquina a 45° el borde quedó a {distancia_mm:.3f}mm del "
        f"plano medio vecino, y debía quedar a 1.500mm"
    )


# ---------------------------------------------------------------------------
# Losas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", ESCALAS)
def test_entrepiso_entra_entre_muros_continuos(scale):
    """Un entrepiso entre dos muros que siguen de largo debe ENTRAR entre las placas.

    Los pisos no recibían NINGÚN recorte: salían con el ancho que tienen entre las pieles
    del modelo y al armar la maqueta no entraban. En un modelo real el entrepiso sobraba
    6.5 cm por lado (2.6 mm de plancha a 1:50) y se trababa. El muro acá no se puede
    acortar: el encuentro cae en su mitad, sigue de largo por arriba y por abajo.
    """
    # Tabique de 5 cm. El espesor importa para poder construir el caso: la losa tiene que
    # terminar contra la CARA interior del muro (si entrara en su cuerpo,
    # `split_wall_groups_at_floors` partiría el muro en dos tramos y el caso pasaría a ser
    # "la losa va entre dos tramos", que se resuelve recortando los muros). Con la losa
    # apoyada en la cara, su borde queda a t/2 del plano medio, y para que haya recorte a
    # TODA escala hace falta t/2 < media placa en la escala más gruesa: 1:20 da 3 cm, así
    # que un muro de 20 cm no sirve para este caso y uno de 5 cm sí.
    t = 0.05
    b = _ObjBuilder()
    b.box(0.0, t, 0.0, 6.0, 0.0, 5.0)            # muro oeste, entero de y=0 a y=6
    b.box(8.0 - t, 8.0, 0.0, 6.0, 0.0, 5.0)      # muro este, idem
    b.box(t, 8.0 - t, 3.0, 3.20, 0.5, 4.5)       # entrepiso a media altura
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    losas = [p for p in paneles if grupos[p.source_group_id].category == "floor"
             and grupos[p.source_group_id].min_y is not None
             and abs(grupos[p.source_group_id].min_y - 3.0) < 0.05]
    assert losas, "no se detectó el entrepiso"

    media_placa_m = PLATE_THICKNESS_M * scale / 2.0
    revisados = 0
    for panel in losas:
        g = grupos[panel.source_group_id]
        marco = panel.frame
        assert marco is not None, "el panel del entrepiso no trae marco 3D"
        o, u, v = marco["origin"], marco["u_axis"], marco["v_axis"]

        for w in work.groups:
            if w.category != "wall" or w.min_y is None or w.max_y is None:
                continue
            # Sólo los muros que ATRAVIESAN el nivel de la losa.
            if not (w.min_y < g.min_y - 0.05 and w.max_y > g.max_y + 0.05):
                continue
            n = normalize(w.representative_normal)
            if abs(n.y) > 0.5:
                continue
            d_muro = mid_plane_offset(w, work.faces, n)
            # Sólo los muros que la losa TOCA. Las tapas laterales de los cajones de muro
            # también cruzan el nivel, pero la losa se queda a medio metro de ellas: ahí
            # no hay encastre y recortar abriría una luz. Mismo criterio que el código.
            bruto = [
                dot(n, v)
                for fi in g.face_indices
                if 0 <= fi < len(work.faces)
                for v in work.faces[fi].vertices
            ]
            if min(abs(min(bruto) - d_muro), abs(max(bruto) - d_muro)) > 0.30:
                continue
            # Borde de la pieza FINAL más cercano al plano de ese muro.
            proy = [
                n.x * (o["x"] + a * u["x"] + c * v["x"])
                + n.y * (o["y"] + a * u["y"] + c * v["y"])
                + n.z * (o["z"] + a * u["z"] + c * v["z"])
                for a, c in ((0.0, 0.0), (marco["width_m"], 0.0),
                             (marco["width_m"], marco["height_m"]), (0.0, marco["height_m"]))
            ]
            borde = min(proy, key=lambda p: abs(p - d_muro))
            distancia_mm = abs(d_muro - borde) / scale * 1000.0
            revisados += 1
            # El borde de la losa tiene que quedar DENTRO de la ranura del muro. La
            # versión anterior afirmaba 1.5mm —el tope contra la cara— y era el
            # comportamiento que se reemplazó: así la losa entraba sin chocar pero nada
            # la sostenía. Ahora la losa llega al plano medio y se mete en una ranura
            # pasante, así que lo que hay que afirmar es que su borde cae dentro del
            # ancho de esa ranura.
            media_ranura_mm = (PLATE_THICKNESS_M + 0.0001) / 2.0 * 1000.0
            assert distancia_mm <= media_ranura_mm + TOL_MM, (
                f"1:{scale:.0f} el borde del entrepiso quedó a {distancia_mm:.2f}mm del "
                f"plano medio del muro g{w.id}: fuera de la ranura de "
                f"{media_ranura_mm * 2:.2f}mm, no engancha"
            )
            # Y que la ranura EXISTA: sin ella la losa queda a fricción y se cae.
            panel_muro = next((p for p in paneles if p.source_group_id == w.id), None)
            assert panel_muro is not None and g.id in (panel_muro.slots_against or []), (
                f"1:{scale:.0f} el muro g{w.id} no recibió ranura para el entrepiso: "
                "la losa entra pero nada la sostiene"
            )
    assert revisados >= 2, f"sólo se midieron {revisados} muros continuos, debían ser 2"


@pytest.mark.parametrize("scale", ESCALAS)
def test_extremo_del_muro_apoya_en_la_cara_de_la_losa_sin_junta_detectada(scale):
    """El extremo del muro topa contra la placa de losa AUNQUE no haya junta detectada.

    Las dos ramas que resolvían esto (`is_wall_on_top` / `is_roof_above_wall`) viven
    dentro del bucle de juntas, y `detect_joints` es topológico: si la losa no comparte
    vértices con el muro, no hay junta y el encuentro se quedaba sin resolver EN SILENCIO.
    Acá el muro va insetado en planta, así que no comparte ningún vértice con la losa.
    """
    b = _ObjBuilder()
    b.box(0.0, 8.0, 2.0, 2.40, 0.0, 6.0)          # losa de 40cm, plano medio y=2.20
    b.box(1.0, 7.0, 2.20, 5.0, 2.0, 2.20)         # muro que NACE en ese plano
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    objetivo_mm = 1.5
    revisados = 0
    for panel in paneles:
        g = grupos[panel.source_group_id]
        if g.category != "wall" or g.min_y is None:
            continue
        if abs(g.min_y - 2.20) > 0.02:      # sólo el muro que este caso construye
            continue
        bruta = _altura_bruta(g, work.faces)
        # Y sólo si la pieza es MÁS ALTA que la placa. A 1:200 media placa son 0.30 m de
        # edificio, así que el canto de la losa —una banda de 0.20 m que el splitter deja
        # como grupo propio— necesitaría un recorte más grande que la pieza entera: el
        # destino la borraría, no se aplica nada y sale sin recortar. Ése es otro problema
        # —una pieza que a esa escala no se puede representar y habría que avisar— y no el
        # que mide este caso.
        if bruta <= PLATE_THICKNESS_M * scale:
            continue
        base_final = g.min_y + (bruta - panel.height_m)
        distancia_mm = abs(base_final - 2.20) / scale * 1000.0
        revisados += 1
        assert distancia_mm == pytest.approx(objetivo_mm, abs=TOL_MM), (
            f"1:{scale:.0f} la base del muro quedó a {distancia_mm:.2f}mm del plano medio "
            f"de la losa y debía quedar a {objetivo_mm:.2f}mm (media placa)"
        )
    assert revisados, "no se encontró el muro del caso"


def _altura_bruta(grupo, faces):
    """Alto del panel SIN recortar, para deducir cuánto se le quitó."""
    oriented = orient_group_normals_outward([grupo])
    res = project_faces_to_2d(
        [faces[i] for i in grupo.face_indices if i < len(faces)],
        oriented.get(grupo.id, grupo.representative_normal),
        "Y",
    )
    return res.height_m if res else 0.0


@pytest.mark.parametrize("scale", ESCALAS)
def test_muro_de_una_sola_chapa_da_UNA_pieza(scale):
    """Un muro de espesor CERO no puede salir dos veces, una por cada cara.

    El clasificador agrupa por dirección de normal, así que una chapa con caras mirando
    para los dos lados quedaba en DOS grupos: mismo plano, mismas medidas, normales
    opuestas. Se cortaban dos piezas idénticas que en la maqueta ocupan el mismo lugar.
    `are_thin_twins` no las unía porque descarta `distance < 1e-4` —el guard que evita
    emparejar un grupo consigo mismo—, y ese mismo guard tapaba este caso. Medido en un
    modelo real del usuario: 21 piezas donde debían ser 17.
    """
    b = _ObjBuilder()
    b.quad((0.0, 0.0, 0.0), (8.0, 0.0, 0.0), (8.0, 0.0, 6.0), (0.0, 0.0, 6.0))   # piso
    b.quad((0.0, 0.0, 6.0), (8.0, 0.0, 6.0), (8.0, 6.0, 6.0), (0.0, 6.0, 6.0))   # muro +Z
    b.quad((0.0, 0.0, 6.0), (0.0, 6.0, 6.0), (8.0, 6.0, 6.0), (8.0, 0.0, 6.0))   # muro -Z
    work, paneles, grupos, pjs = _procesar(b.text(), scale)

    del_muro = [
        p for p in paneles
        if grupos[p.source_group_id].category == "wall"
        and p.width_m > 4.0 and p.height_m > 3.0
    ]
    assert len(del_muro) == 1, (
        f"1:{scale:.0f} la chapa salió como {len(del_muro)} piezas "
        f"({[(p.id, round(p.width_m,2), round(p.height_m,2)) for p in del_muro]}): "
        "es un muro solo, con caras para los dos lados"
    )
    assert verificar_ensamble(paneles, pjs, scale) == [], (
        f"1:{scale:.0f} quedaron piezas ocupando el mismo material"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_losa_de_base_no_se_recorta(scale):
    """Sobre la losa de planta baja APOYAN los muros: no hay que achicarla.

    Es la contraparte del caso anterior y lo que hace que la distinción importe: si se
    recortara toda losa, la de base quedaría más chica que la huella del edificio.
    """
    t = 0.20
    b = _ObjBuilder()
    b.box(0.0, 8.0, 0.0, 0.20, 0.0, 5.0)         # losa de base
    b.box(0.0, t, 0.20, 6.0, 0.0, 5.0)           # muros que NACEN sobre ella
    b.box(8.0 - t, 8.0, 0.20, 6.0, 0.0, 5.0)
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    base = [p for p in paneles if grupos[p.source_group_id].category == "floor"
            and grupos[p.source_group_id].min_y is not None
            and grupos[p.source_group_id].min_y < 0.05]
    assert base, "no se detectó la losa de base"
    for panel in base:
        g = grupos[panel.source_group_id]
        oriented = orient_group_normals_outward([g])
        res = project_faces_to_2d(
            [work.faces[i] for i in g.face_indices if i < len(work.faces)],
            oriented.get(g.id, g.representative_normal),
            "Y",
        )
        if res is None:
            continue
        recorte_mm = (res.width_m - panel.width_m) / scale * 1000.0
        # No se ACHICA nunca. Sí puede crecer: los muros nacen a filo con su borde y la
        # placa de 3 mm ocupa más que los 20 cm del muro del modelo a escalas gruesas, así
        # que la losa se estira hasta la cara exterior de esas placas (ver
        # `test_la_losa_llega_a_la_cara_exterior_de_los_muros_de_su_borde`).
        assert recorte_mm <= 1e-6, (
            f"1:{scale:.0f} la losa de base se achicó {recorte_mm:.2f}mm, y los muros "
            "apoyan sobre ella: no hay nada entre lo que entrar"
        )
        # Lo que crece es, como mucho, lo que la placa excede al muro, por los dos lados.
        exceso_mm = max(0.0, PLATE_THICKNESS_M * scale - t) / scale * 1000.0
        assert -recorte_mm == pytest.approx(exceso_mm, abs=TOL_MM), (
            f"1:{scale:.0f} la losa de base creció {-recorte_mm:.2f}mm y debía crecer "
            f"{exceso_mm:.2f}mm (placa − muro)"
        )


# ---------------------------------------------------------------------------
# Fase D — la verificación del ensamble tiene que valer para algo
#
# Un chequeo que puede dar un falso OK es peor que no tener ninguno. Estos casos son la
# validación del verificador: tiene que dar 0 donde el banco afirma que encastra, >0 donde
# se reintroduce un defecto conocido, y NO condenar los encastres por ranura, que se
# atraviesan a propósito.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", ESCALAS)
def test_verificacion_no_marca_un_ensamble_correcto(scale):
    """La esquina en L encastra —lo afirman los otros casos— así que no debe marcar nada."""
    work, paneles, grupos, pjs = _procesar(_modelo_esquina_L(t=0.20), scale)
    fallos = verificar_ensamble(paneles, pjs, scale)
    assert fallos == [], (
        f"1:{scale:.0f} el verificador marca {len(fallos)} choques en un ensamble que el "
        f"resto del banco da por bueno: {[(f.pieza_a, f.pieza_b, round(f.penetracion_mm,2)) for f in fallos]}"
    )


def _placa(pid, gid, origen, u_dir, v_dir, ancho, alto):
    """Placa rectangular puesta a mano, para probar el verificador contra casos cuya
    respuesta se calcula sin correr el pipeline."""
    from core.services.cutting_sheet import Edge2D, Panel
    from core.services.types import Vec2

    esq = [(0.0, 0.0), (ancho, 0.0), (ancho, alto), (0.0, alto)]
    edges = [
        Edge2D(a=Vec2(*esq[i]), b=Vec2(*esq[(i + 1) % 4])) for i in range(4)
    ]
    return Panel(
        id=pid, group_name=pid, category="wall", floor_index=0,
        width_m=ancho, height_m=alto, edges=edges, source_group_id=gid,
        frame={
            "origin": {"x": origen[0], "y": origen[1], "z": origen[2]},
            "u_axis": {"x": u_dir[0], "y": u_dir[1], "z": u_dir[2]},
            "v_axis": {"x": v_dir[0], "y": v_dir[1], "z": v_dir[2]},
            "normal": {"x": 0.0, "y": 0.0, "z": 0.0},
            "width_m": ancho, "height_m": alto, "mirrored": False,
        },
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_verificacion_detecta_dos_placas_que_se_pisan(scale):
    """Dos placas perpendiculares donde una ATRAVIESA a la otra: tiene que marcarlo.

    Es la otra mitad de la validación: sin este caso, un verificador que devolviera
    siempre la lista vacía pasaría el caso anterior. Se arma a mano en vez de romper el
    pipeline, porque quitarle los recortes al modelo en L hace que la ranura resuelva la
    junta legítimamente — o sea que no queda roto.
    """
    media = PLATE_THICKNESS_M * scale / 2.0
    # A en el plano z=0, de x 0 a 4. B en el plano x=2, de z -1 a 1: lo cruza al medio.
    a = _placa("A1", 1, (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), 4.0, 3.0)
    b = _placa("A2", 2, (2.0, 0.0, -1.0), (0, 0, 1), (0, 1, 0), 2.0, 3.0)
    fallos = verificar_ensamble([a, b], [], scale)
    assert fallos, f"1:{scale:.0f} dos placas que se atraviesan y no se detectó nada"
    # La profundidad es una COTA INFERIOR (sale del muestreo): tiene que ser positiva y no
    # puede pasar de media placa, que es lo máximo que una placa puede meterse en otra
    # antes de salir del otro lado.
    p = fallos[0].penetracion_mm
    assert 0.0 < p <= 1.5 + TOL_MM, (
        f"1:{scale:.0f} penetración informada fuera de rango: {p:.3f}mm (media placa = 1.5)"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_verificacion_no_marca_un_tope_correcto(scale):
    """Un tope bien resuelto es TANGENTE: el borde de A apoya sobre la cara de B.

    Si el verificador marcara esto, condenaría todos los encastres correctos.
    """
    media = PLATE_THICKNESS_M * scale / 2.0
    # B en el plano x=2. A termina justo a media placa de ese plano: apoya, no penetra.
    a = _placa("A1", 1, (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), 2.0 - media, 3.0)
    b = _placa("A2", 2, (2.0, 0.0, -1.0), (0, 0, 1), (0, 1, 0), 2.0, 3.0)
    fallos = verificar_ensamble([a, b], [], scale)
    assert fallos == [], (
        f"1:{scale:.0f} un tope tangente se marcó como choque: "
        f"{[(f.pieza_a, f.pieza_b, round(f.penetracion_mm,3)) for f in fallos]}"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_verificacion_no_condena_un_encastre_por_ranura(scale):
    """Dos placas encastradas SE ATRAVIESAN: la ranura es el hueco que lo permite.

    Una primera versión de este chequeo las marcaba como choque. Es el falso positivo que
    haría inservible toda la Fase D.
    """
    # Cruce en X: un muro atraviesa a otro por el medio de ambos → se resuelve con ranura.
    b = _ObjBuilder()
    t = 0.20
    b.box(-4.0, 4.0, 0.0, 3.0, 0.0, t)
    b.box(-0.1, 0.1, 0.0, 3.0, -3.0, 3.0)
    work, paneles, grupos, pjs = _procesar(b.text(), scale)
    assert pjs, "el cruce en X no generó ninguna ranura: el caso no prueba lo que dice"

    con_ranura = {pair_key(pj.cutter_id, pj.cut_id) for pj in pjs}
    gid = {p.id: p.source_group_id for p in paneles}
    for f in verificar_ensamble(paneles, pjs, scale):
        k = pair_key(gid[f.pieza_a], gid[f.pieza_b])
        assert k not in con_ranura, (
            f"1:{scale:.0f} {f.pieza_a}/{f.pieza_b} tienen ranura entre sí y el "
            "verificador las marcó como choque"
        )


@pytest.mark.parametrize("scale", ESCALAS)
def test_contacto_horizontal_se_resuelve_recortando_la_altura(scale):
    """Dos muros que se encuentran A LO LARGO ceden en ALTURA, no en ancho.

    Un faldón de techo apoyado sobre el borde de un muro: el contacto es horizontal y
    recorre las dos piezas de punta a punta. Preguntar si la junta cae en un extremo
    LATERAL no tiene sentido ahí, y acortar el ancho no resuelve nada. Antes esas juntas
    se marcaban como "cruce en medio de ambos", se delegaban a una ranura que tampoco
    correspondía —no se atraviesan, sólo se tocan— y quedaban sin recorte y sin encastre.
    """
    b = _ObjBuilder()
    b.box(0.0, 8.0, 0.0, 2.0, 0.0, 0.20)                    # muro vertical
    b.losa_inclinada(0.0, 8.0, 0.10, 2.0, 3.10, 5.0, 0.20)  # faldón que apoya en su cima
    work, paneles, grupos, pjs = _procesar(b.text(), scale)

    horizontales = [
        j for j in work.wall_wall_joints
        if work.joints[j.joint_index].horizontal_frac >= 0.5
    ]
    assert horizontales, "el modelo no produjo ninguna unión de contacto horizontal"
    for j in horizontales:
        assert j.yield_group_id is not None, (
            f"1:{scale:.0f} la unión horizontal g{j.group_a}-g{j.group_b} quedó sin "
            "resolver: no se recortó ninguna de las dos y no hay ranura"
        )

    # Y que esas dos piezas efectivamente dejen de pisarse. La Fase D como oráculo del
    # arreglo. Se mira SÓLO el par de cada unión horizontal: el modelo genera además
    # tapas horizontales que se clasifican como piso, y sus encuentros son otro caso
    # (muro-losa) que este test no cubre.
    gid = {p.id: p.source_group_id for p in paneles}
    pares = {pair_key(j.group_a, j.group_b) for j in horizontales}
    choques = [
        f for f in verificar_ensamble(paneles, pjs, scale)
        if pair_key(gid[f.pieza_a], gid[f.pieza_b]) in pares
    ]
    assert choques == [], (
        f"1:{scale:.0f} las piezas de la unión horizontal se siguen pisando: "
        f"{[(f.pieza_a, f.pieza_b, round(f.penetracion_mm, 2)) for f in choques]}"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_la_ranura_llega_a_la_plancha(scale):
    """Una ranura calculada tiene que salir CORTADA en el DXF y en el PDF.

    Es la última milla y estuvo rota todo este tiempo: los dos emisores tenían un
    `continue` que descartaba las aristas de encastre, con el argumento de que eran
    "geometría de ensamble, no del corte". Falso: una ranura es un corte interior —un
    rectángulo cerrado dentro de la pieza— y es lo único que sostiene un entrepiso metido
    entre dos muros continuos. Se calculaban, se reportaban al visor y hasta se usaban
    para excusar interpenetraciones en la verificación, y no llegaban al taller. Medido en
    un modelo real: 16 aristas de ranura calculadas, 0 en el DXF.
    """
    from core.services.cutting_sheet import emit_panel_entities

    b = _ObjBuilder()
    t = 0.20
    b.box(-4.0, 4.0, 0.0, 3.0, 0.0, t)        # muro que corre en X
    b.box(-0.1, 0.1, 0.0, 3.0, -3.0, 3.0)     # muro que lo cruza al medio -> ranura
    work, paneles, grupos, pjs = _procesar(b.text(), scale)
    assert pjs, "el cruce en X no generó ninguna ranura"

    con_ranura = [p for p in paneles if any(getattr(e, "joint", False) for e in p.edges)]
    assert con_ranura, "ninguna pieza recibió aristas de ranura"

    for panel in con_ranura:
        aristas = [e for e in panel.edges if getattr(e, "joint", False)]
        lineas: list = []
        emit_panel_entities(
            lineas, panel.edges, panel.width_m, panel.height_m, panel.id,
            0.0, 0.0, scale, include_text=False,
        )
        # Cada arista dibujada aporta una entidad LINE. Si las de ranura se descartan,
        # el total baja justo en esa cantidad.
        dibujadas = lineas.count("LINE")
        esperadas = sum(
            1 for e in panel.edges if not getattr(e, "score", False) or True
        )
        assert dibujadas >= len(aristas), (
            f"1:{scale:.0f} {panel.id}: {len(aristas)} aristas de ranura y sólo "
            f"{dibujadas} líneas emitidas; la ranura no llega a la plancha"
        )
        # Y que las coordenadas de la ranura estén realmente entre las emitidas.
        emitidas = set()
        for i, x in enumerate(lineas):
            if x == "10" and i + 1 < len(lineas):
                emitidas.add(lineas[i + 1])
        for e in aristas:
            assert any(abs(float(v) - e.a.x) < 1e-6 for v in emitidas), (
                f"1:{scale:.0f} {panel.id}: la arista de ranura en x={e.a.x:.4f} no se "
                "emitió al corte"
            )


def test_dos_vecinos_a_alturas_distintas_no_se_comen_el_borde_entero():
    """Dos vecinos en el MISMO extremo pero a alturas distintas piden recortes distintos.

    Antes se guardaba un solo recorte por borde —el mayor— y se aplicaba a toda la altura:
    la pieza perdía material donde el vecino de abajo sí necesitaba que llegara. Medido en
    un modelo real: 4.00 mm de menos, que son los 20 cm que separan los dos planos.

    Se prueba la función directamente porque el caso es difícil de construir con un OBJ
    sintético sin que el clasificador lo transforme en otra cosa (fusiona la tapa del
    extremo con el vecino, o toma sus caras horizontales como un nivel y parte la
    fachada). La evidencia de punta a punta está en los modelos reales: con el recorte de
    borde entero, 75 topes laterales correctos y 7 mal; con la muesca, 80 y 2.
    """
    from core.review_generate import _aplicar_muescas

    ancho, alto = 10.0, 6.0
    esq = [(0.0, 0.0), (ancho, 0.0), (ancho, alto), (0.0, alto)]
    edges = [
        Edge2D(a=Vec2(*esq[i]), b=Vec2(*esq[(i + 1) % 4])) for i in range(4)
    ]
    # Mismo extremo (el bajo), bandas distintas, profundidades distintas.
    muescas = [(True, 1.0, 0.0, 3.0), (True, 3.0, 3.0, 6.0)]
    res = _aplicar_muescas(edges, ancho, alto, muescas)
    assert res is not None, "la muesca no produjo nada"
    nuevas, w, h, off_u, off_v = res

    # El bounding box se achica sólo lo que se lleva la muesca MENOS profunda: la banda de
    # abajo sigue teniendo material hasta u=1.0, así que el borde de la pieza está ahí y no
    # en el 3.0 de la muesca profunda. Ésta es la diferencia con el recorte de borde entero,
    # que se llevaba los 3.0 en toda la altura.
    assert w == pytest.approx(ancho - 1.0, abs=1e-6), (
        f"el ancho quedó en {w:.3f} y debía quedar en {ancho - 1.0:.3f}"
    )
    # ...pero el material de la banda de abajo tiene que seguir llegando 2 m más adentro
    # que el de la banda de arriba. Con un recorte de borde entero, las dos empezarían en
    # el mismo lugar y la de abajo perdería esos 2 m.
    poly = _material_de_la_pieza_test(nuevas)
    assert poly is not None
    from shapely.geometry import box as _box

    abajo = poly.intersection(_box(-1, 0.1, w + 1, 2.9))
    arriba = poly.intersection(_box(-1, 3.1, w + 1, 5.9))
    assert abajo.bounds[0] == pytest.approx(0.0, abs=1e-6), (
        f"la banda de abajo empieza en {abajo.bounds[0]:.3f} y debía empezar en 0.000: "
        "se le comió material que su vecino necesitaba"
    )
    assert arriba.bounds[0] == pytest.approx(2.0, abs=1e-6), (
        f"la banda de arriba empieza en {arriba.bounds[0]:.3f} y debía empezar en 2.000"
    )


def _material_de_la_pieza_test(edges):
    from core.review_generate import _material_de_la_pieza
    return _material_de_la_pieza(edges)


def test_dos_muescas_iguales_no_acumulan():
    """Restar dos veces la misma zona no puede quitar el doble de material.

    Era el motivo del "un solo recorte por borde": aplicar un clip por junta hacía que un
    muro que cede en varias juntas del mismo lado perdiera la suma de todas (10.3 mm en
    vez de 5.2). Restar rectángulos lo resuelve de raíz.
    """
    from core.review_generate import _aplicar_muescas

    ancho, alto = 10.0, 6.0
    esq = [(0.0, 0.0), (ancho, 0.0), (ancho, alto), (0.0, alto)]
    edges = [Edge2D(a=Vec2(*esq[i]), b=Vec2(*esq[(i + 1) % 4])) for i in range(4)]
    res = _aplicar_muescas(edges, ancho, alto,
                           [(True, 2.0, 0.0, alto), (True, 2.0, 0.0, alto)])
    assert res is not None
    _, w, _, _, _ = res
    assert w == pytest.approx(ancho - 2.0, abs=1e-6), (
        f"dos muescas iguales dejaron el ancho en {w:.3f}: se acumularon"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_un_borde_no_se_recorta_dos_veces(scale):
    """Dos juntas del mismo lado no deben acumular dos recortes sobre el mismo borde."""
    b = _ObjBuilder()
    t = 0.20
    b.box(0.0, 8.0, 0.0, 3.0, 0.0, t)        # muro central
    b.box(0.0, t, 0.0, 3.0, 0.0, 4.0)        # topa en el extremo x=0
    b.box(0.0, t, 0.0, 3.0, -4.0, 0.0)       # otro que topa en el MISMO extremo
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    for panel in paneles:
        g = grupos[panel.source_group_id]
        oriented = orient_group_normals_outward([g])
        res = project_faces_to_2d(
            [work.faces[i] for i in g.face_indices if i < len(work.faces)],
            oriented.get(g.id, g.representative_normal),
            "Y",
        )
        if res is None:
            continue
        recorte_mm = (res.width_m - panel.width_m) / scale * 1000.0
        # Con dos juntas en el mismo borde, el recorte no puede duplicarse.
        assert recorte_mm < 8.0, (
            f"1:{scale:.0f} la pieza {panel.id} perdió {recorte_mm:.2f}mm de largo: "
            "hay recortes acumulados sobre el mismo borde"
        )


def test_si_la_muesca_no_se_puede_calcular_el_recorte_no_se_pierde(monkeypatch):
    """Una muesca que no se puede calcular degrada al recorte de borde, nunca a nada.

    La muesca necesita el POLÍGONO del material, y hay piezas cuyo contorno no cierra:
    cuando una abertura llega al borde (una puerta que baja hasta el piso) las jambas
    salen colapsadas y `polygonize` no arma ninguna cara. Ahí `_aplicar_muescas` devuelve
    None.

    Al introducir la muesca ese None se traducía en no recortar: en un modelo del corpus,
    4 piezas pasaron a salir de 8.00 m en vez de 7.40 y aparecieron 3 choques donde no
    había ninguno. El corpus lo detectó, pero recién dos commits después.

    Acá se fuerza el None sobre una esquina en L, donde el recorte se conoce a mano.
    """
    import core.review_generate as rg

    obj = _modelo_esquina_L()
    _work, con_muesca, _g, _pj = _procesar(obj, 50.0)

    monkeypatch.setattr(rg, "_aplicar_muescas", lambda *a, **k: None)
    _work2, con_fallback, _g2, _pj2 = _procesar(obj, 50.0)

    por_id = {p.id: p for p in con_muesca}
    assert por_id, "el modelo no produjo piezas"
    for p in con_fallback:
        ref = por_id.get(p.id)
        assert ref is not None, f"la pieza {p.id} desapareció al caer al fallback"
        assert p.width_m == pytest.approx(ref.width_m, abs=1e-6), (
            f"{p.id}: con muesca sale {ref.width_m:.4f} m y por el camino de respaldo "
            f"{p.width_m:.4f} m. En una esquina en L la muesca abarca toda la altura, "
            "así que los dos caminos tienen que dar lo mismo: si difieren, el respaldo "
            "está perdiendo el recorte."
        )


def test_un_recorte_no_emite_aristas_repetidas_ni_de_largo_cero():
    """Cortar justo sobre una arista existente duplicaba el contorno.

    Los cierres del recorte se generan pareando los cruces ordenados. Cuando la línea de
    corte cae EXACTAMENTE sobre una arista que ya estaba —pasa siempre que el recorte
    coincide con un borde del modelo, como el canto de 0.30 m de un muro recortado
    0.30 m— esos cierres repiten aristas presentes, y los cruces repetidos generan
    segmentos de largo cero.

    El contorno dejaba de cerrar y el material de la pieza se leía mal: un marco real de
    7.74 m² daba 3.24 m². De ahí salen el área que se le informa al usuario, el recorte
    de las ranuras contra el material y la muesca lateral. Y en la plancha, una arista
    repetida es una línea que el láser corta dos veces.

    El contorno de acá es el de una pieza real del corpus (`31232804-casa.obj`): un marco
    de 0.30 m de banda alrededor de un hueco de 8x6, con una puerta abajo. Se recorta
    justo en y=0.30, que es donde cae su borde interior.
    """
    from core.services.cutting_sheet import clip_panel_at_v

    ring = [
        (0.0, 0.3), (0.0, 5.7), (0.0, 6.0), (8.0, 6.0), (8.0, 5.7), (8.0, 0.3),
        (8.0, 0.0), (4.5, 0.0), (4.5, 0.3), (7.7, 0.3), (7.7, 5.7), (0.3, 5.7),
        (0.3, 0.3), (3.5, 0.3), (3.5, 0.0), (0.0, 0.0), (0.0, 0.3),
    ]
    edges = [
        Edge2D(a=Vec2(*ring[i]), b=Vec2(*ring[i + 1])) for i in range(len(ring) - 1)
    ]

    res = clip_panel_at_v(edges, 0.3, True)
    assert res is not None, "el recorte no produjo nada"

    vistas = set()
    for e in res["edges"]:
        a = (round(e.a.x, 9), round(e.a.y, 9))
        b = (round(e.b.x, 9), round(e.b.y, 9))
        assert a != b, f"el recorte emitió un segmento de largo cero en {a}"
        k = (a, b) if a <= b else (b, a)
        assert k not in vistas, (
            f"el recorte emitió dos veces la arista {k}: el láser la corta dos veces y "
            "el contorno deja de cerrar"
        )
        vistas.add(k)


@pytest.mark.parametrize("scale", ESCALAS)
def test_la_decision_del_usuario_invierte_los_dos_ajustes(scale):
    """No hay convención fija: quién se acorta y quién se alarga sale de la decisión.

    El front le pregunta al usuario en cada cruce cuál se acorta, y puede elegir la
    pasante o la vecina. Así que el mecanismo tiene que ser simétrico: al invertir la
    decisión, los DOS ajustes se dan vuelta. La que antes se acortaba ahora se alarga y
    viceversa, y la esquina cierra igual.

    Si esto falla, el selector del visor no manda: el backend estaría imponiendo su
    criterio y la elección del usuario sería decorativa.
    """
    obj = _modelo_esquina_L()
    work_auto, paneles_auto, grupos_auto, _ = _procesar(obj, scale)
    ww = work_auto.wall_wall_joints[0]
    assert ww.yield_group_id is not None

    forzado = {ww.joint_index: (
        ww.group_b if ww.yield_group_id == ww.group_a else ww.group_a
    )}
    work_inv, paneles_inv, grupos_inv, _ = _procesar(
        obj, scale, wall_wall_decisions=forzado
    )
    # `work.wall_wall_joints` conserva la resolución automática (no se reescribe con las
    # decisiones), así que la decisión se comprueba donde sí se aplica: en los ajustes.
    res_inv = compute_adjustments(
        work_inv.joints, work_inv.groups, forzado, work_inv.faces
    )
    ww_inv = next(w for w in res_inv.wall_wall_joints if w.joint_index == ww.joint_index)
    assert ww_inv.yield_group_id == forzado[ww.joint_index], (
        "la decisión del usuario no llegó a la junta"
    )

    media_mm = PLATE_THICKNESS_M / 2.0 * 1000.0    # 1.5 mm de plancha

    # El invariante se cumple en las dos configuraciones...
    for work, paneles, grupos in ((work_auto, paneles_auto, grupos_auto),
                                  (work_inv, paneles_inv, grupos_inv)):
        for gid in (ww.group_a, ww.group_b):
            d = _borde_mas_cercano_al_plano(
                work, paneles, grupos, gid,
                ww.group_b if gid == ww.group_a else ww.group_a,
            )
            assert d is not None
            assert abs(abs(d) / scale * 1000.0 - media_mm) <= TOL_MM, (
                f"1:{scale:.0f} grupo {gid} quedó a {abs(d) / scale * 1000.0:.2f} mm de "
                f"plancha del plano medio del vecino, debía ser {media_mm:.2f}"
            )

    # ...y los largos se intercambian: el que se acortaba ahora se alarga.
    def ancho(paneles, gid):
        p = next((x for x in paneles if x.source_group_id == gid), None)
        return None if p is None else p.width_m

    a_auto, a_inv = ancho(paneles_auto, ww.group_a), ancho(paneles_inv, ww.group_a)
    b_auto, b_inv = ancho(paneles_auto, ww.group_b), ancho(paneles_inv, ww.group_b)
    assert None not in (a_auto, a_inv, b_auto, b_inv)
    assert (a_inv - a_auto) * (b_inv - b_auto) < 0, (
        f"1:{scale:.0f} al invertir la decisión los dos muros se movieron para el mismo "
        f"lado (A: {a_auto:.4f}→{a_inv:.4f}, B: {b_auto:.4f}→{b_inv:.4f}). Uno tiene que "
        "acortarse y el otro alargarse."
    )


# ---------------------------------------------------------------------------
# Una placa por lugar
#
# El modelo describe un edificio; la maqueta se arma con placas de 3 mm. Lo que en el
# modelo son dos superficies puede ser, a la escala de corte, una sola pieza de MDF — y lo
# que el clasificador llama "pared" puede ser el espesor de una losa. Estos casos fijan
# esa conversión con respuesta calculada a mano.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", ESCALAS)
def test_el_canto_de_una_losa_no_es_una_pieza(scale):
    """Las caras verticales del borde de una losa sólida no se cortan como muros.

    Una losa de 20 m con 30 cm de espesor tiene un canto de 6 m²: vertical, y por encima
    del área mínima. Salía como una "pared" de 20 m × 0.30 m —una tira de 1.5 mm de plancha
    a 1:200, más angosta que la placa— y entraba al cálculo de juntas. En `demo.obj` eran
    11 de 50 piezas.
    """
    t = 0.20
    b = _ObjBuilder()
    b.box(0.0, 20.0, 0.0, 0.30, 0.0, 8.0)          # losa de base, sólida
    # Dos muros de verdad encima, RETIRADOS del borde: el caso limpio. El caso en que el
    # testero de un muro queda a filo con el canto va aparte, en
    # `test_el_canto_no_sobrevive_agrupado_con_los_testeros`.
    b.box(1.0, 1.0 + t, 0.30, 3.30, 1.0, 7.0)
    b.box(19.0 - t, 19.0, 0.30, 3.30, 1.0, 7.0)
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    muros = [p for p in paneles if grupos[p.source_group_id].category == "wall"]
    cantos = [p for p in muros if grupos[p.source_group_id].max_y <= 0.30 + 1e-6]
    assert not cantos, (
        f"1:{scale:.0f} el canto de la losa salió como pieza: "
        f"{[(p.id, round(p.width_m, 2), round(p.height_m, 2)) for p in cantos]}"
    )
    assert len(muros) == 2, f"1:{scale:.0f} se esperaban los 2 muros, hay {len(muros)}"
    assert any(
        g.category == "discard" and g.max_y is not None and g.max_y <= 0.30 + 1e-6
        and abs(g.representative_normal.y) < 0.5
        for g in work.groups
    ), "los cantos tienen que quedar como DESCARTADOS (rescatables), no desaparecer"


def _modelo_muro_con_revestimiento(separacion):
    """Esquina en L más una chapa paralela al muro A, a `separacion` de su plano medio.

    Muro A: x ∈ [0, 8], z ∈ [0, 0.20] -> plano medio z = 0.10
    Muro B: x ∈ [0, 0.20], z ∈ [0, 6]
    Chapa:  x ∈ [6, 8], una sola cara, en z = 0.10 + separacion

    La chapa está en una punta y es mucho más corta que el muro a propósito: así el
    clasificador NO la toma por gemela del muro (su criterio es del modelo: centroides
    alineados) y llega a la fabricación como un grupo aparte, que es el caso real.
    """
    b = _ObjBuilder()
    b.box(0.0, 8.0, 0.0, 3.0, 0.0, 0.20)
    b.box(0.0, 0.20, 0.0, 3.0, 0.0, 6.0)
    z = 0.10 + separacion
    b.quad((6.0, 0.0, z), (8.0, 0.0, z), (8.0, 3.0, z), (6.0, 3.0, z))
    return b.text()


@pytest.mark.parametrize("scale", ESCALAS)
def test_dos_superficies_paralelas_son_una_pieza_si_la_placa_no_entra_dos_veces(scale):
    """A menos de UNA placa de distancia no hay lugar físico para dos piezas.

    La chapa está a 11 cm del plano medio del muro. La placa son 6 cm de edificio a 1:20,
    15 a 1:50, 30 a 1:100 y 60 a 1:200: sólo a 1:20 entran las dos; a partir de 1:50 sus
    volúmenes se pisan y tienen que cortarse como una sola. La respuesta depende de la
    escala y no puede no depender.
    """
    separacion = 0.11
    work, paneles, grupos, pjs = _procesar(
        _modelo_muro_con_revestimiento(separacion), scale
    )
    placa = PLATE_THICKNESS_M * scale
    # Piezas paralelas al muro A (normal en Z) que tocan la zona de la chapa.
    en_z = [
        p for p in paneles
        if grupos[p.source_group_id].category == "wall"
        and abs(grupos[p.source_group_id].representative_normal.z) > 0.9
    ]
    if separacion < placa:
        assert len(en_z) == 1, (
            f"1:{scale:.0f} la placa ocupa {placa * 100:.0f} cm de edificio y las "
            f"dos superficies están a {separacion * 100:.0f} cm: tiene que ser UNA pieza, "
            f"salieron {len(en_z)}"
        )
        assert verificar_ensamble(paneles, pjs, scale) == [], (
            f"1:{scale:.0f} quedaron piezas ocupando el mismo material"
        )
        assert any("UNA sola pieza" in w for w in work.warnings), (
            "fundir dos superficies del modelo tiene que avisarse, no hacerse en silencio"
        )
    else:
        assert len(en_z) == 2, (
            f"1:{scale:.0f} hay lugar para las dos placas (placa = "
            f"{placa * 100:.1f} cm, separación {separacion * 100:.0f} cm) y "
            f"salieron {len(en_z)} piezas"
        )


def _modelo_muro_con_piel_interior_suelta(espesor):
    """Muro de `espesor` cuya piel interior el modelo trae partida: el primer metro va
    con el muro (piel exterior + interior + testeros) y el resto de la piel interior es
    un grupo suelto, como la piel de un ambiente cortada donde llega un tabique.

    El centroide del muro queda casi sobre su piel exterior (es casi toda su área), así
    que la piel suelta está a ~`espesor` de él.
    """
    e = espesor
    b = _ObjBuilder()
    b.quad((0.0, 0.0, e), (8.0, 0.0, e), (8.0, 3.0, e), (0.0, 3.0, e))
    b.quad((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 3.0, 0.0), (0.0, 3.0, 0.0))
    b.quad((0.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 3.0, e), (0.0, 0.0, e))
    b.quad((1.0, 0.0, 0.0), (1.0, 0.0, e), (1.0, 3.0, e), (1.0, 3.0, 0.0))
    b.quad((5.0, 0.0, 0.0), (5.0, 3.0, 0.0), (8.0, 3.0, 0.0), (8.0, 0.0, 0.0))
    return b.text()


@pytest.mark.parametrize("scale", (50.0, 100.0))
def test_la_piel_interior_de_un_muro_grueso_se_funde_aunque_su_centroide_este_lejos(scale):
    """Las dos pieles de un muro macizo son UNA placa, también si el muro mide más que
    la tolerancia de coplanaridad de las fusiones del usuario (30 cm entre centroides).

    El detector de placas superpuestas las empareja (espalda con espalda, a menos de
    `ESPESOR_MAX_MURO_M`), pero `apply_merges` volvía a filtrarlas con la guarda pensada
    para la selección del usuario y la piel quedaba suelta, en el plano de su cara: a
    media placa del plano medio del muro. En un modelo real eran 16 pieles y, a 1:100,
    seis uniones "montadas una sobre otra (1.5 mm)".
    """
    from core.review_generate import _una_placa_por_lugar

    parsed = parse_obj(_modelo_muro_con_piel_interior_suelta(0.34))
    p1 = parse_pipeline("sintetico.obj", parsed["faces"], parsed["warnings"], force_axis="Y")
    suelta = [
        g for g in p1.groups
        if g.category == "wall" and abs(g.centroid.z) < 1e-6 and g.centroid.x > 5.0
    ]
    assert len(suelta) == 1, "el modelo tiene que traer la piel interior como grupo propio"
    work, _ = _una_placa_por_lugar(p1, scale, None, None)
    vivos = {g.id for g in work.groups}
    assert suelta[0].id not in vivos, (
        f"1:{scale:.0f} la piel interior de un muro de 34 cm quedó como pieza aparte"
    )
    assert any("UNA sola pieza" in w for w in work.warnings)


def test_las_decisiones_del_usuario_sobreviven_a_la_fusion():
    """La decisión es sobre un PAR de piezas; el índice de junta es sólo cómo viaja.

    Fundir superficies reconstruye la lista de juntas y el mismo índice pasa a nombrar
    otra unión. La decisión se traduce a {par de grupos -> quién cede} con la lista vieja
    y se vuelve a ubicar en la nueva; si nombraba una superficie absorbida, vale para la
    pieza que la absorbió. Sin esto, elegir quién cede en una esquina y después cambiar
    de escala podía recortar un muro ajeno.
    """
    from core.review_generate import _una_placa_por_lugar
    from core.services.plate_intersect import pair_key

    parsed = parse_obj(_modelo_muro_con_revestimiento(0.11))
    p1 = parse_pipeline("sintetico.obj", parsed["faces"], parsed["warnings"], force_axis="Y")
    forzadas = _forzar_lo_contrario(p1)
    assert forzadas, "el modelo tiene que tener al menos una unión con sugerencia"

    work, traducidas = _una_placa_por_lugar(p1, 100.0, None, dict(forzadas))
    assert len(work.groups) < len(p1.groups), "a 1:100 la chapa tiene que fundirse"
    assert traducidas, "las decisiones no pueden perderse al fundir"

    vivos = {g.id for g in work.groups}
    for ji, cede in traducidas.items():
        j = work.joints[ji]
        assert cede in (j.group_a, j.group_b), (
            f"la decisión {ji} -> {cede} quedó apuntando a la junta "
            f"{j.group_a}/{j.group_b}, de la que ese grupo no participa"
        )
    # Toda decisión original entre dos grupos que siguen vivos se conserva tal cual.
    por_par = {
        pair_key(work.joints[ji].group_a, work.joints[ji].group_b): cede
        for ji, cede in traducidas.items()
    }
    for ji, cede in forzadas.items():
        j = p1.joints[ji]
        if j.group_a in vivos and j.group_b in vivos:
            assert por_par.get(pair_key(j.group_a, j.group_b)) == cede

    # Y aplicarlas no deja ninguna ignorada.
    res = compute_adjustments(work.joints, work.groups, traducidas, work.faces)
    assert res.decisiones_ignoradas == []


@pytest.mark.parametrize("scale", ESCALAS)
def test_dos_placas_paralelas_montadas_no_se_informan_como_union_no_detectada(scale):
    """El verificador tiene que decir lo que pasa, no culpar a una junta que no existe.

    Dos placas paralelas que se pisan no forman una unión: no hay encuentro que el
    detector pudiera ver ni recorte que falte. Se rotulaban "no_detectada" —"el sistema
    no reconoció la unión"— y eso mandaba a buscar el problema donde no estaba: eran 104
    de 120 choques sumando los dos modelos del repo.
    """
    # Las dos en planos z = cte, separadas un cuarto de placa: se pisan seguro.
    sep = PLATE_THICKNESS_M * scale / 4.0
    a = _placa("A1", 1, (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), 4.0, 3.0)
    b = _placa("A2", 2, (1.0, 0.0, sep), (1, 0, 0), (0, 1, 0), 4.0, 3.0)
    fallos = verificar_ensamble([a, b], [], scale)
    assert fallos, f"1:{scale:.0f} dos placas montadas una sobre otra y no se detectó"
    assert fallos[0].causa == "superpuestas", (
        f"1:{scale:.0f} causa informada: {fallos[0].causa!r}"
    )
    from core.services.assembly_verify import MENSAJES
    assert MENSAJES.get("superpuestas"), "la causa nueva tiene que tener mensaje"


@pytest.mark.parametrize("scale", ESCALAS)
def test_una_pieza_mas_fina_que_la_placa_se_avisa(scale):
    """Una tira más angosta que el espesor del MDF no se puede armar: hay que decirlo.

    Un antepecho de 20 cm de alto mide 10 mm de plancha a 1:20 y 1 mm a 1:200. Mientras
    mide más que los 3 mm de la placa es una pieza; por debajo es una tira más fina que
    el canto del material. Salía a la plancha igual y sin ningún aviso.
    """
    from core.review_generate import _aviso_piezas_mas_finas_que_la_placa

    alto = 0.20
    tira = _placa("A7", 7, (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), 6.0, alto)
    normal = _placa("A8", 8, (0.0, 0.0, 5.0), (1, 0, 0), (0, 1, 0), 6.0, 3.0)
    aviso = _aviso_piezas_mas_finas_que_la_placa([tira, normal], scale)
    if alto < PLATE_THICKNESS_M * scale:
        assert aviso and "A7" in aviso and "A8" not in aviso, (
            f"1:{scale:.0f} la tira mide {alto / scale * 1000:.1f} mm de plancha y no "
            f"se avisó: {aviso!r}"
        )
    else:
        assert aviso is None, f"1:{scale:.0f} aviso de más: {aviso!r}"


@pytest.mark.parametrize("scale", ESCALAS)
def test_la_losa_llega_a_la_cara_exterior_de_los_muros_de_su_borde(scale):
    """Un muro que apoya en el borde de la losa no puede tener media placa en el aire.

    Caso medido por el usuario sobre el DXF: "la pared no coincide con el borde del piso
    por unos 3 mm". Dos muros de UNA SOLA CARA parados exactamente sobre los bordes de una
    losa de 8 m. En el modelo no tienen espesor; en la maqueta son placas de 3 mm
    centradas en su plano, así que cada una asoma 1.5 mm por fuera de una losa que
    conserve la huella del modelo. La losa tiene que medir 8 m + una placa entera, en
    cualquier escala, y no crecer en la dirección en la que no hay muros.
    """
    b = _ObjBuilder()
    b.quad((0.0, 0.0, 0.0), (8.0, 0.0, 0.0), (8.0, 0.0, 5.0), (0.0, 0.0, 5.0))     # losa
    b.quad((0.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 3.0, 5.0), (0.0, 0.0, 5.0))     # muro x=0
    b.quad((8.0, 0.0, 0.0), (8.0, 0.0, 5.0), (8.0, 3.0, 5.0), (8.0, 3.0, 0.0))     # muro x=8
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    losas = [p for p in paneles if grupos[p.source_group_id].category == "floor"]
    assert len(losas) == 1, f"se esperaba una losa, hay {len(losas)}"
    losa = losas[0]
    placa = PLATE_THICKNESS_M * scale
    largo, ancho = max(losa.width_m, losa.height_m), min(losa.width_m, losa.height_m)
    assert (largo - 8.0) / scale * 1000.0 == pytest.approx(3.0, abs=TOL_MM), (
        f"1:{scale:.0f} la losa mide {largo:.3f} m entre los muros; con una placa de "
        f"{placa * 100:.0f} cm de edificio por lado tenía que medir {8.0 + placa:.3f}"
    )
    assert ancho == pytest.approx(5.0, abs=1e-6), (
        f"1:{scale:.0f} la losa creció a {ancho:.3f} m donde no apoya ningún muro"
    )


@pytest.mark.parametrize("scale", ESCALAS)
def test_el_canto_no_sobrevive_agrupado_con_los_testeros(scale):
    """El canto de la losa tampoco es pieza cuando viene agrupado con otra cosa.

    Dos muros que nacen A FILO con el borde de la losa: sus testeros (20 cm × 3 m) son
    coplanares con el canto y lo tocan, así que el clasificador arma un solo grupo con
    forma de U —canto más dos testeros— de 19.7 m × 3.3 m. Ese grupo no cabe en el espesor
    de la losa y la regla "el grupo entero es canto" lo dejaba pasar: salía como una pieza
    de casi 20 m. Se decide cara por cara: el canto se saca y lo que queda (dos testeros
    de 0.6 m²) no llega al área mínima.
    """
    t = 0.20
    b = _ObjBuilder()
    b.box(0.0, 20.0, 0.0, 0.30, 0.0, 8.0)          # losa de base, sólida
    b.box(0.0, t, 0.30, 3.30, 0.0, 8.0)            # muros a filo con los cuatro bordes
    b.box(20.0 - t, 20.0, 0.30, 3.30, 0.0, 8.0)
    work, paneles, grupos, _ = _procesar(b.text(), scale)

    muros = [p for p in paneles if grupos[p.source_group_id].category == "wall"]
    largos = [p for p in muros if max(p.width_m, p.height_m) > 12.0]
    assert not largos, (
        f"1:{scale:.0f} salió una pieza del largo de la losa, que sólo puede ser su canto: "
        f"{[(p.id, round(p.width_m, 2), round(p.height_m, 2)) for p in largos]}"
    )
    assert len(muros) == 2, (
        f"1:{scale:.0f} se esperaban los 2 muros, hay {len(muros)}: "
        f"{[(p.id, round(p.width_m, 2), round(p.height_m, 2)) for p in muros]}"
    )

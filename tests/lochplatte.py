"""Schreibt eine Platine mit vielen Bohrungen als STEP-Text, ohne CAD-Kern (der bräuchte dafür Minuten)."""
import math


def schreiben(ziel, breite, hoehe, zahl, radius=0.3, dicke=1.6, name="PCB"):
    zeilen, nr = [], [0]

    def neu(t):
        nr[0] += 1
        zeilen.append(f"#{nr[0]}={t};")
        return nr[0]

    def punkt(p):
        return neu("CARTESIAN_POINT('',(%.6f,%.6f,%.6f))" % tuple(p))

    def richtung(p):
        return neu("DIRECTION('',(%.6f,%.6f,%.6f))" % tuple(p))

    def achse(p, z=(0, 0, 1), x=(1, 0, 0)):
        return neu(f"AXIS2_PLACEMENT_3D('',#{punkt(p)},#{richtung(z)},#{richtung(x)})")

    def ecke(p):
        return neu(f"VERTEX_POINT('',#{punkt(p)})")

    def linie(a, b, p, q):
        d = [y - x for x, y in zip(p, q)]
        w = math.sqrt(sum(x * x for x in d))
        v = neu(f"VECTOR('',#{richtung([x / w for x in d])},{w:.6f})")
        return neu(f"EDGE_CURVE('',#{a},#{b},#{neu(f'''LINE('',#{punkt(p)},#{v})''')},.T.)")

    def kreis(a, p, r):
        k = neu(f"CIRCLE('',#{achse(p)},{r:.6f})")
        return neu(f"EDGE_CURVE('',#{a},#{a},#{k},.T.)")

    def rand(kanten, art="FACE_BOUND"):
        o = [neu(f"ORIENTED_EDGE('',*,*,#{k},{'.T.' if v else '.F.'})") for k, v in kanten]
        return neu(f"{art}('',#{neu('EDGE_LOOP(%s,(%s))' % (chr(39) * 2, ','.join(f'#{q}' for q in o)))},.T.)")

    def flaeche(raender, f, vor=True):
        return neu(f"ADVANCED_FACE('',({','.join(f'#{q}' for q in raender)}),#{f},{'.T.' if vor else '.F.'})")
    e = [(0, 0), (breite, 0), (breite, hoehe), (0, hoehe)]
    u, o = [ecke((*p, -dicke)) for p in e], [ecke((*p, 0)) for p in e]
    ku = [linie(u[i], u[(i + 1) % 4], (*e[i], -dicke), (*e[(i + 1) % 4], -dicke)) for i in range(4)]
    ko = [linie(o[i], o[(i + 1) % 4], (*e[i], 0), (*e[(i + 1) % 4], 0)) for i in range(4)]
    ks = [linie(u[i], o[i], (*e[i], -dicke), (*e[i], 0)) for i in range(4)]
    unten, oben = [rand([(k, False) for k in ku[::-1]], "FACE_OUTER_BOUND")], [rand([(k, True) for k in ko], "FACE_OUTER_BOUND")]
    fl = []
    for i, n in enumerate(((0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0))):
        fl.append(flaeche([rand([(ku[i], True), (ks[(i + 1) % 4], True), (ko[i], False), (ks[i], False)])],
                          neu(f"PLANE('',#{achse((*e[i], -dicke), n, (0, 0, 1))})")))
    s = math.sqrt(breite * hoehe / zahl)
    loecher = [((i + 0.5) * s, (j + 0.5) * s) for i in range(int(breite / s)) for j in range(int(hoehe / s))]
    for x, y in loecher:
        a, b = ecke((x + radius, y, -dicke)), ecke((x + radius, y, 0))
        k0, k1 = kreis(a, (x, y, -dicke), radius), kreis(b, (x, y, 0), radius)
        n = linie(a, b, (x + radius, y, -dicke), (x + radius, y, 0))
        z = neu(f"CYLINDRICAL_SURFACE('',#{achse((x, y, -dicke))},{radius:.6f})")
        fl.append(flaeche([rand([(k0, False), (n, True), (k1, True), (n, False)])], z, False))
        unten.append(rand([(k0, True)]))
        oben.append(rand([(k1, False)]))
    fl.append(flaeche(unten, neu(f"PLANE('',#{achse((0, 0, -dicke))})"), False))
    fl.append(flaeche(oben, neu(f"PLANE('',#{achse((0, 0, 0))})")))
    h = neu("CLOSED_SHELL('',(%s))" % ",".join(f"#{q}" for q in fl))
    k = neu(f"MANIFOLD_SOLID_BREP('{name}',#{h})")
    mm = neu("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
    rad = neu("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    sr = neu("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    g = neu(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{mm},'distance_accuracy_value','')")
    c = neu(f"( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{g})) "
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{sr})) REPRESENTATION_CONTEXT('','') )")
    ac = neu("APPLICATION_CONTEXT('')")
    p = neu(f"PRODUCT('Platine','Platine','',(#{neu(f'''PRODUCT_CONTEXT('',#{ac},'mechanical')''')}))")
    pf = neu(f"PRODUCT_DEFINITION_FORMATION('','',#{p})")
    pd = neu(f"PRODUCT_DEFINITION('design','',#{pf},#{neu(f'''PRODUCT_DEFINITION_CONTEXT('part definition',#{ac},'design')''')})")
    ps = neu(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    neu(f"SHAPE_DEFINITION_REPRESENTATION(#{ps},#{neu(f'''ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{k}),#{c})''')})")
    with open(ziel, "w", encoding="ascii") as f:
        f.write("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('p','2026-01-01T00:00:00',(''),(''),'','','');\n"
                "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n" + "\n".join(zeilen) + "\nENDSEC;\nEND-ISO-10303-21;\n")
    return len(loecher)

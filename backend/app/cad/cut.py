"""Контурът за рязане (cut.dxf): само линиите, по които минава лазерът или фрезата, 1:1 в мм, без размери и рамка.

Прави се само за детайл с едно и също сечение по цялата дебелина (пластина, зъбно колело без главина): друг не може да
се изреже от лист, а контурът му би изглеждал верен. Кривите стават прави и дъги, защото много от програмите за лазери
не отварят сплайни.
"""

from pathlib import Path

AT = (0.06, 0.35, 0.65, 0.94)  # височините на сеченията (дял от дебелината)
SAME = 0.004  # толкова може да се различават по площ и по място (дял)
THICK = 0.6  # дебелината е най-много толкова от по-малката страна: иначе не е пластина
NEAR = 0.002  # мм: толкова може дъгите да са встрани от кривата


def profile(shape, volume: float):
    """(сечението, дебелината в мм), или None, ако сечението не е едно и също навсякъде. volume: обемът на детайла."""
    import cadquery as cq

    b = shape.BoundingBox()
    if not 0 < b.zlen <= THICK * min(b.xlen, b.ylen):
        return None
    size = max(b.xlen, b.ylen)
    cuts = []
    for t in AT:
        sheet = cq.Face.makePlane(2 * size, 2 * size, cq.Vector(b.center.x, b.center.y, b.zmin + t * b.zlen))
        got = shape.intersect(sheet)
        if not got.Faces():
            return None
        cuts.append(got)
    first = cuts[0]
    area = first.Area()
    for c in cuts[1:]:
        if abs(c.Area() - area) > SAME * area or len(c.Faces()) != len(first.Faces()):
            return None
        if (c.Center() - first.Center() - cq.Vector(0, 0, c.Center().z - first.Center().z)).Length > SAME * size:
            return None
    if abs(area * b.zlen - volume) > 2 * SAME * volume:  # фаска или плитък джоб между сеченията
        return None
    return first, float(b.zlen)


def write(shape, volume: float, path: Path) -> float | None:
    """Записва контура и връща дебелината на листа (мм), или None, когато детайлът не е за рязане от лист."""
    import cadquery as cq
    from ezdxf import units

    got = profile(shape, volume)
    if got is None:
        return None
    face, thick = got
    flat = face.moved(cq.Location(cq.Vector(0, 0, -face.Center().z)))
    cq.exporters.exportDXF(cq.Workplane().add(flat.Faces()), str(path), approx="arc", tolerance=NEAR, doc_units=units.MM)
    return round(thick, 2)

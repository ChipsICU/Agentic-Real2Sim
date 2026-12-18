"""Compile triangles/OBJ with standard library geometry and optional Pillow labels."""
import math
import os

from .contracts import validate_spec
from .io_utils import write


def tube(path, radius, sides=16):
    """Sweep a closed circular section along a non-reversing polyline."""
    def sub(a, b): return [x-y for x,y in zip(a,b)]
    def dot(a, b): return sum(x*y for x,y in zip(a,b))
    def unit(v):
        norm = math.sqrt(dot(v,v))
        if norm < 1e-10:
            raise ValueError("tube contains a zero-length segment or reverses direction")
        return [x/norm for x in v]
    def cross(a,b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    segments = [unit(sub(b,a)) for a,b in zip(path,path[1:])]
    tangents = [segments[0]] + [unit([x+y for x,y in zip(a,b)]) for a,b in zip(segments,segments[1:])] + [segments[-1]]
    vertices, faces, normal = [], [], None
    for point, tangent in zip(path,tangents):
        if normal is None or abs(dot(normal,tangent)) > .99:
            axis = min(([1,0,0],[0,1,0],[0,0,1]), key=lambda v:abs(dot(v,tangent)))
            normal = unit(cross(tangent,axis))
        else:
            normal = unit(sub(normal,[dot(normal,tangent)*x for x in tangent]))
        binormal = cross(tangent,normal)
        for i in range(sides):
            a = i*2*math.pi/sides
            vertices.append([point[j]+radius*(math.cos(a)*normal[j]+math.sin(a)*binormal[j]) for j in range(3)])
    for ring in range(len(path)-1):
        for i in range(sides):
            a=ring*sides+i; b=ring*sides+(i+1)%sides
            faces += [[a,b,b+sides],[a,b+sides,a+sides]]
    vertices += [list(path[0]),list(path[-1])]
    for i in range(sides):
        faces += [[len(vertices)-2,(i+1)%sides,i],
                  [len(vertices)-1,(len(path)-1)*sides+i,(len(path)-1)*sides+(i+1)%sides]]
    return vertices,faces


def rotate(v, angles):
    x, y, z = v
    a, b, c = angles
    y, z = math.cos(a)*y-math.sin(a)*z, math.sin(a)*y+math.cos(a)*z
    x, z = math.cos(b)*x+math.sin(b)*z, -math.sin(b)*x+math.cos(b)*z
    x, y = math.cos(c)*x-math.sin(c)*y, math.sin(c)*x+math.cos(c)*y
    return [x, y, z]


def mesh(shape, generated=None):
    kind = shape["kind"]
    if kind == "box":
        a, b, c = [n/2 for n in shape["size_m"]]
        vertices = [[-a,-b,-c],[a,-b,-c],[a,b,-c],[-a,b,-c],
                    [-a,-b,c],[a,-b,c],[a,b,c],[-a,b,c]]
        faces = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                 [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
    elif kind == "label":
        a,b = [x/2 for x in shape["size_m"][:2]]
        vertices, faces = [[-a,-b,0],[a,-b,0],[a,b,0],[-a,b,0]], [[0,1,2],[0,2,3]]
    elif kind == "cylinder":
        n, r, h = 32, shape["radius_m"], shape["height_m"]/2
        vertices = [[r*math.cos(i*2*math.pi/n), r*math.sin(i*2*math.pi/n), z]
                    for z in (-h, h) for i in range(n)] + [[0,0,-h], [0,0,h]]
        faces = []
        for i in range(n):
            j = (i+1) % n
            faces += [[i,j,n+j],[i,n+j,n+i],[2*n,j,i],[2*n+1,n+i,n+j]]
    elif kind == "sphere":
        n, rings, r = 32, 16, shape["radius_m"]
        vertices = [[0,0,r]]
        for j in range(1, rings):
            theta = j*math.pi/rings
            vertices += [[r*math.sin(theta)*math.cos(i*2*math.pi/n),
                          r*math.sin(theta)*math.sin(i*2*math.pi/n), r*math.cos(theta)] for i in range(n)]
        vertices += [[0,0,-r]]
        faces = [[0,1+i,1+(i+1)%n] for i in range(n)]
        for j in range(rings-2):
            for i in range(n):
                a, b = 1+j*n+i, 1+j*n+(i+1)%n
                faces += [[a,a+n,b+n],[a,b+n,b]]
        offset = 1+(rings-2)*n
        faces += [[len(vertices)-1,offset+(i+1)%n,offset+i] for i in range(n)]
    elif kind == "tube":
        vertices, faces = tube(shape["path_m"], shape["radius_m"])
    elif kind == "cable":
        from .geometry_tools import sample_route
        route=sample_route(shape["path_m"],shape["cable"]["subdivisions"])
        if 'floor_z_m' in shape['cable']:
            for point in route:point[2]=max(point[2],shape['cable']['floor_z_m']+shape['radius_m'])
        vertices, faces = tube(route, shape["radius_m"])
    elif kind in {"rounded_box", "tray", "extrusion"}:
        from .geometry_tools import solid_polygon, rounded_outline, tray
        if kind=="tray":
            vertices,faces=tray(shape["size_m"],shape["wall_m"],shape["corner_radius_m"])
        elif kind=="rounded_box":
            vertices,faces=solid_polygon(rounded_outline(*shape["size_m"][:2],shape["corner_radius_m"]),shape["size_m"][2])
        else:
            vertices,faces=solid_polygon(shape["polygon_m"],shape["height_m"])
    elif kind == "generated_mesh":
        if generated is None:
            raise ValueError("generated_mesh needs a completed model job")
        vertices, faces = generated["vertices_m"], generated["triangles"]
    elif kind == "panel":
        vertices, faces = generated["vertices_m"], generated["triangles"]
    elif kind == "annulus":
        from .photo import annulus
        vertices, faces = annulus(shape)
    else:
        vertices, faces = shape["vertices_m"], shape["triangles"]
    transformed = []
    for v in vertices:
        v = rotate(v, shape["rpy_rad"])
        transformed.append([v[i]+shape["center_m"][i] for i in range(3)])
    for face in faces:
        a, b, c = [transformed[i] for i in face]
        u, v = [b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)]
        cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        if sum(x*x for x in cross) <= 1e-30:
            raise ValueError("degenerate triangle: " + shape["id"])
    return transformed, faces


def build(spec, source_input, output, generated=None, run=None):
    validate_spec(spec, source_input)
    from .photo import textures, panel
    photo_textures = textures(spec, source_input, output, run) if spec.get("textures") else {}
    materials = {m["id"]: m for m in spec["materials"]}
    records, points, obj_lines, mtl_lines, lengths = [], [], ["mtllib object.mtl"], [], {}
    for material in spec["materials"]:
        mtl_lines += ["newmtl " + material["id"], "Kd " + " ".join(map(str, material["color_srgb"])),
                      "d " + str(material["opacity"]), ""]
    offset, uv_offset = 1, 1
    for link in spec["links"]:
        shapes = {s["id"]:s for s in link["shapes"]}
        for shape in link["shapes"]:
            model = (generated or {}).get(shape["id"])
            texture_id = materials[shape["material"]].get("texture")
            texture = photo_textures[texture_id]["texture_file"] if texture_id else None
            uv = shape.get("uv")
            if shape["kind"] == "panel":
                vertices, faces, uv = panel(shape, output/texture if texture else None)
                model = {"vertices_m": vertices, "triangles": faces}
            vertices, faces = mesh(shape, model)
            host = None
            if "surface_anchor" in shape:
                anchor = shape["surface_anchor"]
                host = shapes[anchor["panel"]]
                local = [(anchor["uv"][i]-.5)*host["size_m"][i] for i in range(2)] + [anchor["normal_offset_m"]]
                vertices = [rotate([v[i]+local[i] for i in range(3)],host["rpy_rad"]) for v in vertices]
                vertices = [[v[i]+host["center_m"][i] for i in range(3)] for v in vertices]
            if texture:
                mtl_lines += ["newmtl photo_"+shape["id"], "Kd 1 1 1", "d 1", "map_Kd "+texture, ""]
            if shape["kind"] == "label":
                from PIL import Image, ImageDraw, ImageFont
                from .io_utils import digest
                requested_font = os.environ.get("OBJECT_BUILDER_FONT")
                if requested_font:
                    font = ImageFont.truetype(requested_font,100)
                else:
                    try:
                        font = ImageFont.truetype("NotoSansCJK-Regular.ttc",100)
                    except OSError:
                        font = ImageFont.load_default(size=100)
                text = shape["text"].replace("\\n", "\n")
                measure = ImageDraw.Draw(Image.new("RGBA",(1,1)))
                bbox = measure.multiline_textbbox((0,0),text,font=font,spacing=10)
                label = Image.new("RGBA", (int(bbox[2]-bbox[0])+8, int(bbox[3]-bbox[1])+8))
                color = next(m["color_srgb"] for m in spec["materials"] if m["id"]==shape["material"])
                ImageDraw.Draw(label).multiline_text((4-bbox[0],4-bbox[1]),text,font=font,spacing=10,
                                                    fill=tuple(round(x*255) for x in color)+(255,))
                texture = "labels/"+shape["id"]+".png"
                (output/"labels").mkdir(exist_ok=True)
                label.save(output/texture)
                font_path = getattr(font,"path",None)
                write(output/"labels"/(shape["id"]+".json"),{
                    "text":text,"size_px":list(label.size),"texture_sha256":digest(output/texture),
                    "font_name":os.path.basename(font_path) if font_path else "Pillow default",
                    "font_sha256":digest(font_path) if isinstance(font_path,str) and os.path.isfile(font_path) else None,
                    "scope":"Rasterized observed text, not exact trademark typography"})
                mtl_lines += ["newmtl label_"+shape["id"], "Kd 1 1 1", "d 1",
                              "map_Kd "+texture, "map_d -imfchan a "+texture, ""]
            if shape["kind"] == "tube":
                lengths[shape["id"]] = sum(math.dist(a,b) for a,b in zip(shape["path_m"],shape["path_m"][1:]))
            for instance, shift in enumerate(shape.get("repeat_offsets_m", [[0,0,0]])):
                if host:
                    shift = rotate(shift,host["rpy_rad"])
                name = shape["id"] if "repeat_offsets_m" not in shape else shape["id"]+f"_instance_{instance:03d}"
                local = [[v[i]+shift[i] for i in range(3)] for v in vertices]
                world = [[v[i]+link["origin_m"][i] for i in range(3)] for v in local]
                if shape.get("role")!="collision":
                    points.extend(world)
                if any(r["id"] == name for r in records):
                    raise ValueError("expanded shape identifier collision: " + name)
                records.append({"id": name, "source_shape":shape["id"], "link": link["id"], "material": shape["material"],
                                "collision": shape["collision"], "vertices_m": local, "triangles": faces,
                                "role":shape.get("role","both"), "normals_policy":shape.get("normals","flat")})
                from .geometry_tools import audit_mesh
                audit,normals=audit_mesh(records[-1])
                records[-1]["audit"]=audit
                if shape.get("normals")=="smooth":
                    records[-1]["normals"]=normals
                channels=materials[shape["material"]].get("maps",{})
                if channels:
                    records[-1].update(texture_files={channel:photo_textures[tid]["texture_file"] for channel,tid in channels.items()},uv=uv)
                if shape["kind"]=="cable":
                    records[-1]["cable"]={**shape["cable"],"controls_m":[[rotate(p,shape["rpy_rad"])[i]+shape["center_m"][i] for i in range(3)] for p in shape["path_m"]],"radius_m":shape["radius_m"]}
                if "bounds_group" in shape:
                    records[-1]["bounds_group"] = shape["bounds_group"]
                if texture:
                    records[-1].update(texture_file=texture, uv=uv or [[0,0],[1,0],[1,1],[0,1]],
                                       texture_alpha=shape["kind"]=="label")
                if model and "colors_srgb" in model:
                    records[-1]["colors_srgb"] = model["colors_srgb"]
                obj_lines += ["o " + name, "usemtl " + (("label_" if shape["kind"]=="label" else "photo_")+shape["id"] if texture else shape["material"])]
                for i, v in enumerate(world):
                    color = model["colors_srgb"][i] if model and "colors_srgb" in model else []
                    obj_lines.append("v " + " ".join(format(x, ".12g") for x in [*v, *color]))
                if texture:
                    actual_uv = uv or [[0,0],[1,0],[1,1],[0,1]]
                    obj_lines += ["vt " + " ".join(map(str, row)) for row in actual_uv]
                    obj_lines += ["f " + " ".join(f"{x+offset}/{x+uv_offset}" for x in f) for f in faces]
                    uv_offset += len(actual_uv)
                else:
                    obj_lines += ["f " + " ".join(str(x+offset) for x in f) for f in faces]
                offset += len(vertices)
    bounds = [[min(v[i] for v in points) for i in range(3)], [max(v[i] for v in points) for i in range(3)]]
    write(output / "object.json", spec)
    write(output / "geometry.json", {"frame": spec["frame"], "meshes": records, "bounds_m": bounds})
    write(output / "mesh-audit.json", {"meshes":[r["audit"] for r in records],
           "scope":"Static topology only; closed geometry does not establish valid contact or visual fidelity."})
    (output / "object.obj").write_text("\n".join(obj_lines) + "\n")
    (output / "object.mtl").write_text("\n".join(mtl_lines))
    report = {"status": "PASS", "level": "static_geometry", "bounds_m": bounds,
              "vertices": len(points), "triangles": sum(len(x["triangles"]) for x in records),
              "tube_centerline_lengths_m": lengths,
              "tube_centerline_total_lengths_m": {
                  s["id"]:lengths[s["id"]]*len(s.get("repeat_offsets_m",[[0,0,0]]))
                  for l in spec["links"] for s in l["shapes"] if s["kind"]=="tube"},
              "collision_approximation": "Each convex collider is a convex hull; use separate parts for holes.",
              "simulation": "NOT_EVALUATED", "visual_fidelity": "NOT_EVALUATED",
              "task": "NOT_EVALUATED", "real_world": "NOT_EVALUATED"}
    report["link_bounds_m"] = {}
    for link in spec["links"]:
        vertices = [[v[i]+link["origin_m"][i] for i in range(3)]
                    for record in records if record["link"]==link["id"] for v in record["vertices_m"]]
        report["link_bounds_m"][link["id"]] = [[min(v[i] for v in vertices) for i in range(3)],
                                                 [max(v[i] for v in vertices) for i in range(3)]]
    report["group_bounds_m"] = {}
    origins = {l["id"]:l["origin_m"] for l in spec["links"]}
    for group in sorted({r["bounds_group"] for r in records if "bounds_group" in r}):
        selected = [r for r in records if r.get("bounds_group")==group]
        vertices = [[v[i]+origins[r["link"]][i] for i in range(3)] for r in selected for v in r["vertices_m"]]
        lo = [min(v[i] for v in vertices) for i in range(3)]
        hi = [max(v[i] for v in vertices) for i in range(3)]
        report["group_bounds_m"][group] = {"min":lo,"max":hi,"size":[hi[i]-lo[i] for i in range(3)],
                                           "meshes":[r["id"] for r in selected]}
    report['part_dimensions_checks']=[]
    for rule in source_input.get('part_dimensions',[]):
        measured=report['group_bounds_m'].get(rule['part'],{}).get('size')
        if measured is None and rule['part'] in report['link_bounds_m']:
            lo,hi=report['link_bounds_m'][rule['part']];measured=[b-a for a,b in zip(lo,hi)]
        passed=measured is not None and all(abs(a-b)<=rule['tolerance_m'] for a,b in zip(measured,rule['xyz_m']))
        report['part_dimensions_checks'].append({**rule,'measured_m':measured,'passed':passed})
        if not passed:report['status']='FAIL'
    if source_input.get("dimensions"):
        rule=source_input["dimensions"]
        measured=[bounds[1][i]-bounds[0][i] for i in range(3)]
        if rule["scope"]=="body":
            measured=report["group_bounds_m"].get("body",{}).get("size")
        report["dimensions_check"]={"expected_m":rule["xyz_m"],"measured_m":measured,
            "tolerance_m":rule["tolerance_m"],"scope":rule["scope"],
            "passed":measured is not None and all(abs(a-b)<=rule["tolerance_m"] for a,b in zip(measured,rule["xyz_m"]))}
        if not report["dimensions_check"]["passed"]:report["status"]="FAIL"
    write(output / "static-report.json", report)
    return report

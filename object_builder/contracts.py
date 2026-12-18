"""JSON contracts and semantic checks; no simulator, model SDK or repository imports."""
import math
import re


def obj(fields, optional=()):
    return {"type": "object", "properties": fields,
            "required": [k for k in fields if k not in optional], "additionalProperties": False}


def array(item, low=0, high=256):
    return {"type": "array", "items": item, "minItems": low, "maxItems": high}


TEXT = {"type": "string", "minLength": 1, "maxLength": 8000}
ID = {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_]{0,63}$"}
NUM = {"type": "number"}
POS = {"type": "number", "exclusiveMinimum": 0}
NONNEG = {"type": "number", "minimum": 0}
UNIT = {"type": "number", "minimum": 0, "maximum": 1}
BOOL = {"type": "boolean"}
NULL = {"type": "null"}
VEC3 = array(NUM, 3, 3)
SIZE = array(POS, 3, 3)
SOURCE = array(TEXT, 1, 32)
ORIGINS = ["user_measurement", "user_requirement", "image_observation", "agent_estimate", "assumption", "unknown", "standard_reference"]
PROPERTY = obj({"id": ID, "value": {"anyOf": [NUM, BOOL, TEXT, VEC3, NULL]},
                "unit": TEXT, "origin": {"enum": ORIGINS}, "evidence": SOURCE})
REQUIREMENT = obj({"id": ID, "kind": {"enum": ["visual", "dimensional", "physical", "functional"]},
                   "description": TEXT, "required": BOOL})
INPUT = obj({"schema_version": {"const": "1.0"}, "description": TEXT,
             "images": array(obj({"id": ID, "path": TEXT, "description": TEXT}), 0, 16),
             "properties": array(PROPERTY, 0, 128), "task": {"anyOf": [TEXT, NULL]},
             "requirements": array(REQUIREMENT, 1, 64),
             "workflow": {"enum": ["standard", "photo"]},
             "dimensions": obj({"xyz_m": SIZE, "tolerance_m": POS,
                                "scope": {"enum": ["overall", "body"]}, "source": TEXT}),
             "appearance": obj({"remove_green_spill": BOOL})},
            optional=("workflow", "dimensions", "appearance"))
VEC2 = array(NUM, 2, 2)
UV2 = array(UNIT, 2, 2)
TEXTURE = obj({"id": ID, "image": ID, "corners_uv": array(UV2, 4, 4),
               "size_px": array({"type": "integer", "minimum": 64, "maximum": 2048}, 2, 2),
               "neutralize_green": BOOL,
               "fill_regions": array(obj({"min_uv": UV2, "max_uv": UV2,
                                           "method": {"enum": ["inpaint", "local_surface"]}}, optional=("method",)), 0, 32),
               "edge_fill_px": {"type": "integer", "minimum": 0, "maximum": 64},
               "source": SOURCE, "reason": TEXT})
GROUNDING = obj({"status": {"enum": ["ready", "needs_input"]},
    "image_observations": array(obj({"image": ID, "visible_faces": array(TEXT, 0, 8),
        "observations": TEXT, "uncertainties": TEXT}), 1, 16),
    "parts": array(obj({"id": ID, "description": TEXT, "attachment": TEXT,
        "evidence_images": array(ID, 1, 16), "geometry_plan": TEXT}), 1, 128),
    "dimensions_xyz_m": {"anyOf": [SIZE, NULL]}, "dimension_reason": TEXT,
    "questions": array(TEXT, 0, 16), "construction_plan": TEXT,
    "appearance_plan": TEXT, "uncertainties": array(TEXT, 0, 64)})
MATERIAL = obj({"id": ID, "color_srgb": array(UNIT, 3, 3), "roughness": UNIT,
                "metallic": UNIT, "opacity": UNIT, "source": SOURCE,
                "texture": ID,
                "dielectric": obj({"ior": {"type": "number", "minimum": 1},
                                   "transmission_color": array(UNIT, 3, 3),
                                   "attenuation_distance_m": POS, "thin_walled": BOOL})},
               optional=("dielectric", "texture"))
MATERIAL['properties']['color_srgb']['description'] = 'Base color in sRGB; when a base-color texture is connected this color multiplies the texture in linear space. Use [1,1,1] to preserve photographed colors.'
PANEL_REGION = obj({"kind": {"enum": ["ellipse", "rectangle"]},
                    "center_uv": UV2, "size_uv": array(POS, 2, 2)})
PANEL = obj({"corner_radius_m": NONNEG,
             "resolution": array({"type": "integer", "minimum": 2, "maximum": 256}, 2, 2),
             "holes": array(PANEL_REGION, 0, 32),
             "perforation": obj({"region": PANEL_REGION,
                "dark_threshold": {"type": "integer", "minimum": 1, "maximum": 254}})},
            optional=("perforation",))
GENERATION = obj({"backend": {"const": "sam3d"}, "image": ID,
                  "mask": ID, "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647}}, optional=("mask",))
SHAPE = obj({"id": ID, "kind": {"enum": ["box", "cylinder", "sphere", "tube", "label", "mesh", "generated_mesh", "panel", "annulus"]},
             "center_m": VEC3, "rpy_rad": VEC3, "material": ID,
             "collision": {"enum": ["none", "convex"]}, "source": SOURCE,
             "bounds_group": ID,
             "size_m": SIZE, "radius_m": POS, "height_m": POS,
             "path_m": array(VEC3, 2, 256), "repeat_offsets_m": array(VEC3, 1, 256),
             "text": {"type":"string", "minLength":1, "maxLength":512},
             "panel": PANEL, "inner_radius_m": POS,
             "uv": array(UV2, 3, 20000),
             "surface_anchor": obj({"panel": ID, "uv": UV2, "normal_offset_m": NUM}),
             "generation": GENERATION, "vertices_m": array(VEC3, 3, 20000),
             "triangles": array(array({"type": "integer", "minimum": 0}, 3, 3), 1, 40000)},
            optional=("size_m", "radius_m", "height_m", "path_m", "text", "bounds_group", "repeat_offsets_m", "vertices_m", "triangles", "generation", "panel", "inner_radius_m", "uv", "surface_anchor"))
LINK = obj({"id": ID, "origin_m": VEC3, "mass_property": ID,
            "friction_property": ID, "shapes": array(SHAPE, 1, 128)})
JOINT = obj({"id": ID, "kind": {"enum": ["fixed", "revolute", "prismatic"]},
             "parent": ID, "child": ID, "pivot_m": VEC3, "axis": {"enum": ["X", "Y", "Z"]},
             "limits": array(NUM, 2, 2), "source": SOURCE})
PROBE = obj({"id": ID, "joint": ID, "target": NUM, "tolerance": POS,
             "stiffness": POS, "damping": NONNEG, "max_force": POS,
             "duration_s": {"type": "number", "minimum": .1, "maximum": 10},
             "requirement": ID, "source": SOURCE})
STANDARD = obj({"id": ID, "designation": TEXT, "edition": TEXT, "title": TEXT,
                "clause": TEXT, "source": TEXT, "quote": TEXT,
                "use": {"enum": ["metadata", "normative"]},
                "applicability": {"enum": ["confirmed", "assumed", "unknown"]},
                "applicability_reason": TEXT})
VIEW = obj({"id": ID, "center_m": VEC3, "size_m": SIZE, "direction": VEC3,
            "source": SOURCE,
            "joint_positions": array(obj({"joint": ID, "position": NUM}), 0, 63)},
           optional=("joint_positions",))
SPEC = obj({"schema_version": {"const": "1.0"}, "object_id": ID, "description": TEXT,
            "frame": {"const": "right_handed_X_right_Y_back_Z_up_metres"},
            "base": ID, "fixed_base": BOOL, "properties": array(PROPERTY, 1, 128),
            "free_roots": array(ID, 0, 32),
            "assumptions": array(obj({"id": ID, "description": TEXT}), 0, 128),
            "materials": array(MATERIAL, 1, 128), "links": array(LINK, 1, 64),
            "joints": array(JOINT, 0, 63), "probes": array(PROBE, 0, 32),
            "textures": array(TEXTURE, 0, 32),
            "standards": array(STANDARD, 0, 64), "views": array(VIEW, 0, 12)}, optional=("standards", "views", "free_roots", "textures"))
CHECK = obj({"requirement": ID, "status": {"enum": ["PASS", "FAIL", "UNKNOWN"]},
             "evidence": SOURCE, "reason": TEXT})
REVIEW = obj({"decision": {"enum": ["accept", "revise", "stop"]},
              "checks": array(CHECK, 1, 64), "reason": TEXT,
              "instructions": array(TEXT, 0, 64)})
PRODUCER = obj({"kind": {"enum": ["agent", "manual", "fixture"]}, "name": TEXT})

# Additive v1.1 contracts. Old 1.0 documents retain their original defaults;
# new capabilities are explicit, never inferred from material/prim names.
for schema in (INPUT, SPEC):
    schema["properties"]["schema_version"] = {"enum": ["1.0", "1.1"]}
REQUIREMENT["properties"]["kind"]["enum"].append("motion_visual")
PART_DIMENSION = obj({"part": ID, "xyz_m": SIZE, "tolerance_m": POS, "source": TEXT})
INPUT["properties"]["part_dimensions"] = array(PART_DIMENSION, 0, 64)
DETAIL = obj({"id": ID, "part": ID, "description": TEXT, "images": array(ID, 1, 16),
              "representation": {"enum": ["geometry", "texture", "material", "unknown"]},
              "required": BOOL})
GROUNDING["properties"].update(details=array(DETAIL, 0, 128),
    part_dimensions=array(PART_DIMENSION, 0, 64),
    decisions=array(obj({"id": ID, "reason": TEXT, "evidence": SOURCE, "uncertainty": TEXT}), 0, 128))
SHAPE["properties"]["kind"]["enum"] += ["rounded_box", "tray", "extrusion", "cable"]
SHAPE["properties"].update(
    role={"enum": ["visual", "collision", "both"]},
    normals={"enum": ["flat", "smooth"]},
    corner_radius_m=NONNEG, wall_m=POS,
    polygon_m=array(VEC2, 3, 128),
    cable=obj({"subdivisions": {"type": "integer", "minimum": 2, "maximum": 32},
               "anchor_link": ID, "anchor_point_m": VEC3, "floor_z_m": NUM},
              optional=("anchor_link", "anchor_point_m", "floor_z_m")))
MATERIAL["properties"]["maps"] = obj({key: ID for key in ("base_color", "roughness", "normal")},
                                                        optional=("base_color", "roughness", "normal"))
MATERIAL["properties"]["normal_scale"] = NONNEG
CAMERA = obj({"eye_m": VEC3, "target_m": VEC3, "up": VEC3, "focal_length_mm": POS,
              "horizontal_aperture_mm": POS, "source_image": ID, "rms_px": NONNEG},
             optional=("source_image", "rms_px"))
CAMERA['properties']['source_size_px']=array(POS,2,2)
VIEW["properties"].update(camera=CAMERA, visible_links=array(ID, 1, 64))
MOTION = obj({"id": ID, "view": ID, "joint": ID, "range": array(NUM, 2, 2),
              "duration_s": {"type": "number", "minimum": 1, "maximum": 20},
              "fps": {"type": "integer", "minimum": 8, "maximum": 30},
              "tracked_shape": ID, "requirement": ID})
SPEC["properties"].update(motions=array(MOTION, 0, 4),
    detail_bindings=array(obj({"detail": ID, "shapes": array(ID, 1, 128)}), 0, 128),
    render_profile={"enum": ["default", "transmissive"]})
MATING = obj({"id": ID, "moving_link": ID, "socket_link": ID, "axis": VEC3,
              "start_m": VEC3, "seated_m": VEC3, "offset_m": VEC3,
              "blocked_shortfall_m": POS, "tolerance_m": POS,
              "duration_s": {"type": "number", "minimum": 2, "maximum": 12},
              "max_force_N": POS, "requirement": ID, "source": SOURCE})
SPEC["properties"]["mating_tests"] = array(MATING, 0, 4)
ISSUE = obj({"id": ID, "target": TEXT, "severity": {"enum": ["error", "warning"]},
             "evidence": SOURCE, "repair": TEXT, "regressions": array(TEXT, 0, 64)})
REVIEW["properties"]["issues"] = array(ISSUE, 0, 64)
REVIEW["properties"]["restore_parent"] = BOOL
PATCH = obj({"parent_sha256": TEXT, "reason": TEXT,
             "operations": array(obj({"op": {"enum": ["replace", "add", "remove"]},
                                       "path": TEXT, "value_json": TEXT}, optional=("value_json",)), 1, 64),
             "allowed_removals": array(ID, 0, 128), "allow_physics_change": BOOL})


def validate(value, schema, path="$"):
    """Validate the exact JSON-Schema subset emitted by this module."""
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                validate(value, branch, path)
                return
            except ValueError:
                pass
        raise ValueError(f"{path}: no matching type")
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: unsupported value {value!r}")
    kind = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool,
             "number": (int, float), "integer": int, "null": type(None)}
    if kind and (not isinstance(value, types[kind]) or
                 (kind in ("number", "integer") and isinstance(value, bool))):
        raise ValueError(f"{path}: expected {kind}")
    if kind in ("number", "integer"):
        if not math.isfinite(value):
            raise ValueError(f"{path}: nonfinite number")
        for key, invalid in (("minimum", lambda b: value < b),
                             ("exclusiveMinimum", lambda b: value <= b),
                             ("maximum", lambda b: value > b)):
            if key in schema and invalid(schema[key]):
                raise ValueError(f"{path}: violates {key}")
    if kind == "string":
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 100000):
            raise ValueError(f"{path}: invalid length")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            raise ValueError(f"{path}: invalid identifier")
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 100000):
            raise ValueError(f"{path}: invalid item count")
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]")
    if kind == "object":
        missing = set(schema["required"]) - value.keys()
        extra = value.keys() - schema["properties"].keys()
        if missing or extra:
            raise ValueError(f"{path}: missing={sorted(missing)}, extra={sorted(extra)}")
        for key, item in value.items():
            validate(item, schema["properties"][key], f"{path}.{key}")


def index(items):
    result = {item["id"]: item for item in items}
    if len(result) != len(items):
        raise ValueError("duplicate identifiers")
    return result


def properties(items):
    result = index(items)
    for p in items:
        if (p["origin"] == "unknown") != (p["value"] is None):
            raise ValueError("unknown properties must have null values, and non-unknown properties must not be null: " + p["id"])
        if p["unit"] in ("kg", "dimensionless") and p["value"] is not None:
            if type(p["value"]) not in (int, float) or p["value"] < 0:
                raise ValueError("mass/friction values must be nonnegative numbers")
            if p["origin"] == "image_observation":
                raise ValueError("mass/friction cannot be measured from an image")
    return result


def validate_input(data):
    validate(data, INPUT)
    index(data["images"]); index(data["requirements"]); properties(data["properties"])
    if data.get("workflow") == "photo" and not data["images"]:
        raise ValueError("photo workflow requires at least one image")
    if any(r["kind"] == "dimensional" for r in data["requirements"]) and not (data.get("dimensions") or data.get('part_dimensions')):
        raise ValueError("dimensional requirement needs explicit dimensions")
    return data


def validate_texture(texture, source_input):
    """Use identical texture checks for previews and full compilation."""
    validate(texture, TEXTURE)
    if texture["image"] not in {x["id"] for x in source_input["images"]}:
        raise ValueError("texture references unknown source image")
    corners = texture["corners_uv"]
    cross = []
    for i in range(4):
        a, b, d = corners[i], corners[(i+1)%4], corners[(i+2)%4]
        cross.append((b[0]-a[0])*(d[1]-b[1])-(b[1]-a[1])*(d[0]-b[0]))
    if min(abs(v) for v in cross) < 1e-6 or not (all(v>0 for v in cross) or all(v<0 for v in cross)):
        raise ValueError("texture corners must form a nondegenerate convex cyclic quadrilateral")
    for region in texture["fill_regions"]:
        if any(a>=b for a,b in zip(region["min_uv"],region["max_uv"])):
            raise ValueError("texture fill region must have positive area")
    if texture["neutralize_green"] and not source_input.get("appearance",{}).get("remove_green_spill",False):
        raise ValueError("green neutralization requires explicit input appearance policy")
    return texture


def validate_spec(data, source_input):
    validate(data, SPEC)
    p = properties(data["properties"])
    links, materials, joints = index(data["links"]), index(data["materials"]), index(data["joints"])
    assumptions = index(data["assumptions"])
    textures = index(data.get("textures", []))
    standards = index(data.get("standards", []))
    refs = {"input:description", "input:task"}
    if source_input.get("dimensions"):
        refs.add("input:dimensions")
    refs |= {"input:" + x["id"] for x in source_input["properties"]}
    refs |= {"image:" + x["id"] for x in source_input["images"]}
    refs |= {"assumption:" + k for k in assumptions}
    refs |= {"property:" + k for k in p}
    refs |= {"standard:" + k for k in standards}

    def sources(entries):
        if set(entries) - refs:
            raise ValueError(f"unresolved source references: {set(entries) - refs}")

    for item in [*p.values(), *materials.values(), *joints.values(), *data["probes"]]:
        sources(item.get("source", item.get("evidence", [])))
    for texture in textures.values():
        sources(texture["source"])
        validate_texture(texture, source_input)
    for mat in materials.values():
        if "texture" in mat and mat["texture"] not in textures:
            raise ValueError("material references unknown texture")
        if set(mat.get("maps", {}).values()) - textures.keys():
            raise ValueError("material map references unknown texture")
    index(data.get("views", []))
    for view in data.get("views", []):
        sources(view["source"])
        if not view.get("camera") and sum(v*v for v in view["direction"][:2]) < 1e-12:
            raise ValueError("inspection view direction must not be parallel to the Z up vector")
        if set(view.get("visible_links", [])) - links.keys():
            raise ValueError("view references unknown visible link")
        if view.get("camera"):
            cam=view["camera"]
            delta=[a-b for a,b in zip(cam["eye_m"],cam["target_m"])]
            cross=[delta[1]*cam["up"][2]-delta[2]*cam["up"][1],
                   delta[2]*cam["up"][0]-delta[0]*cam["up"][2],
                   delta[0]*cam["up"][1]-delta[1]*cam["up"][0]]
            if sum(x*x for x in cross)<1e-12:
                raise ValueError("camera up is parallel to viewing direction")
        positioned = set()
        for pose in view.get("joint_positions", []):
            joint = joints.get(pose["joint"])
            if joint is None or joint["kind"] == "fixed":
                raise ValueError("inspection pose requires a known movable joint")
            if pose["joint"] in positioned:
                raise ValueError("duplicate inspection joint position")
            positioned.add(pose["joint"])
            if not joint["limits"][0] <= pose["position"] <= joint["limits"][1]:
                raise ValueError("inspection joint position is outside limits")
    supplied = {item["id"] for item in source_input["properties"]}
    for key, prop in p.items():
        # An explicit input acceptance tolerance is a constraint, never a new
        # measurement. It may be repeated under an Agent-selected property ID.
        # All new physical measurements still require an original property.
        input_tolerance = (prop["origin"] == "user_requirement" and prop["unit"] == "m"
                           and source_input.get("dimensions") is not None
                           and prop["value"] == source_input["dimensions"]["tolerance_m"])
        if prop["origin"] in {"user_measurement", "user_requirement"} and key not in supplied and not input_tolerance:
            raise ValueError("new user measurement/requirement must come from input: " + key +
                             "; use origin=assumption or agent_estimate for inferred values and preserve original properties")
        if prop["origin"] == "standard_reference":
            cited = [standards[r.split(":", 1)[1]] for r in prop["evidence"] if r.startswith("standard:")]
            if not cited or any(s["use"] != "normative" or s["applicability"] != "confirmed" for s in cited):
                raise ValueError("standard-derived property needs a normative clause with confirmed applicability")

    def trace_property(key, seen):
        if key in seen:
            raise ValueError("cyclic property evidence")
        for ref in p[key]["evidence"]:
            if ref.startswith("property:"):
                trace_property(ref.split(":", 1)[1], seen | {key})

    for key in p:
        trace_property(key, set())
    # Explicit input facts are immutable: assumptions must use new identifiers.
    for original in source_input["properties"]:
        if original["id"] not in p or p[original["id"]] != original:
            raise ValueError("input property changed or omitted: " + original["id"])
    if data["base"] not in links:
        raise ValueError("unknown base link")
    roots = [data["base"], *data.get("free_roots", [])]
    if len(set(roots)) != len(roots) or set(roots) - links.keys():
        raise ValueError("free_roots must identify distinct links other than base")
    shape_ids = []
    for link in links.values():
        local_shapes = index(link["shapes"])
        for field, unit in (("mass_property", "kg"), ("friction_property", "dimensionless")):
            prop = p.get(link[field])
            if not prop or prop["unit"] != unit:
                raise ValueError("missing or incorrectly dimensioned " + field)
            if unit == "kg" and prop["value"] is not None and prop["value"] <= 0:
                raise ValueError("mass must be positive or unknown")
        for shape in link["shapes"]:
            shape_ids.append(shape["id"]); sources(shape["source"])
            if "surface_anchor" in shape:
                host = local_shapes.get(shape["surface_anchor"]["panel"])
                if not host or host["kind"] != "panel" or "surface_anchor" in host:
                    raise ValueError("surface anchor requires an unanchored panel in the same link")
                if shape["center_m"] != [0, 0, 0]:
                    raise ValueError("anchored shape center_m must be zero; use uv/normal_offset_m")
            if shape["material"] not in materials:
                raise ValueError("unknown material")
            if shape.get("role")=="collision" and shape["collision"]=="none":
                raise ValueError("collision-only shape requires a collider")
            if shape.get("role")=="visual" and shape["collision"]!="none":
                raise ValueError("visual-only shape must not collide")
            needed = {"box": {"size_m"}, "sphere": {"radius_m"},
                      "cylinder": {"radius_m", "height_m"}, "mesh": {"vertices_m", "triangles"},
                      "generated_mesh": {"generation", "size_m"}, "tube": {"path_m", "radius_m"},
                      "label": {"text", "size_m"}, "panel": {"size_m", "panel"},
                      "annulus": {"radius_m", "inner_radius_m", "height_m"},
                      "rounded_box": {"size_m", "corner_radius_m"},
                      "tray": {"size_m", "wall_m", "corner_radius_m"},
                      "extrusion": {"polygon_m", "height_m"},
                      "cable": {"path_m", "radius_m", "cable"}}[shape["kind"]]
            geometry = set(shape) & {"size_m", "radius_m", "height_m", "path_m", "text", "vertices_m", "triangles", "generation", "panel", "inner_radius_m", "corner_radius_m", "wall_m", "polygon_m", "cable"}
            if geometry != needed:
                raise ValueError("shape geometry does not match kind")
            textured = "texture" in materials[shape["material"]] or bool(materials[shape["material"]].get("maps"))
            if textured and shape["kind"] not in {"panel", "mesh"}:
                raise ValueError("photo textures require panel or mesh with explicit UV")
            if "uv" in shape and (shape["kind"] != "mesh" or len(shape["uv"])!=len(shape["vertices_m"])):
                raise ValueError("mesh UV must match its vertices")
            if textured and shape["kind"]=="mesh" and "uv" not in shape:
                raise ValueError("textured mesh requires explicit UV")
            if shape["kind"] == "annulus" and shape["inner_radius_m"]>=shape["radius_m"]:
                raise ValueError("annulus inner radius must be smaller than outer radius")
            if shape["kind"] == "panel":
                if shape["collision"] != "none":
                    raise ValueError("panel is a visual surface; author separate solid wall colliders")
                if shape["panel"]["corner_radius_m"]>min(shape["size_m"][:2])/2:
                    raise ValueError("panel corner radius exceeds half size")
                if "perforation" in shape["panel"] and not textured:
                    raise ValueError("photo perforation requires textured panel")
            if shape["kind"] in {"tube", "cable"}:
                if shape["collision"] != "none":
                    raise ValueError("tube is visual geometry; use explicit segment colliders, not a whole-cable convex hull")
                for a, b in zip(shape["path_m"], shape["path_m"][1:]):
                    if sum((x-y)**2 for x,y in zip(a,b)) < 1e-16:
                        raise ValueError("tube has a zero-length segment")
                if shape["kind"]=="cable" and shape["cable"].get("anchor_link"):
                    if shape["cable"]["anchor_link"] not in links or "anchor_point_m" not in shape["cable"]:
                        raise ValueError("cable anchor requires existing link and local point")
            if shape["kind"]=="rounded_box" and shape["corner_radius_m"]>=min(shape["size_m"][:2])/2:
                raise ValueError("rounded box radius too large")
            if shape["kind"]=="tray" and (2*shape["wall_m"]>=min(shape["size_m"][:2]) or shape["wall_m"]>=shape["size_m"][2]):
                raise ValueError("tray wall consumes interior")
            if shape["kind"]=="extrusion":
                polygon=shape["polygon_m"]
                crosses=[(b[0]-a[0])*(d[1]-b[1])-(b[1]-a[1])*(d[0]-b[0]) for a,b,d in zip(polygon,polygon[1:]+polygon[:1],polygon[2:]+polygon[:2])]
                if min(crosses)<-1e-14 or max(crosses)<=0:
                    raise ValueError("extrusion polygon must be convex counter-clockwise")
            if shape["kind"] == "label" and shape["collision"] != "none":
                raise ValueError("label geometry must have collision none")
            if shape["kind"] == "mesh":
                for face in shape["triangles"]:
                    if len(set(face)) != 3 or max(face) >= len(shape["vertices_m"]):
                        raise ValueError("invalid triangle indices")
            if shape["kind"] == "generated_mesh":
                images = {x["id"] for x in source_input["images"]}
                for key in ("image", "mask"):
                    if key in shape["generation"] and shape["generation"][key] not in images:
                        raise ValueError("generator references unknown input image")
    if len(set(shape_ids)) != len(shape_ids):
        raise ValueError("duplicate shape identifiers")
    parents = {}
    for joint in joints.values():
        if data["fixed_base"] and joint["id"] == "FixedBase":
            raise ValueError("FixedBase is reserved for the world attachment")
        parent, child = joint["parent"], joint["child"]
        if parent not in links or child not in links or child in roots or child in parents:
            raise ValueError("joints must form trees rooted at base and declared free_roots")
        parents[child] = parent
        lo, hi = joint["limits"]
        if joint["kind"] == "fixed":
            if (lo, hi) != (0, 0):
                raise ValueError("fixed joint limits must be zero")
        elif not lo <= 0 <= hi or lo >= hi:
            raise ValueError("joint limits must contain rest configuration zero")
    for link in links:
        seen = set()
        current = link
        while current not in roots:
            if current in seen or current not in parents:
                raise ValueError("disconnected or cyclic link tree")
            seen.add(current); current = parents[current]
    reqs = {r["id"]: r for r in source_input["requirements"]}
    for motion in data.get("motions", []):
        joint=joints.get(motion["joint"])
        if not joint or joint["kind"]=="fixed" or motion["view"] not in {v["id"] for v in data.get("views",[])}:
            raise ValueError("motion needs movable joint and named view")
        if motion["tracked_shape"] not in shape_ids or motion["requirement"] not in reqs:
            raise ValueError("motion references unknown shape or requirement")
        if any(not joint["limits"][0]<=v<=joint["limits"][1] for v in motion["range"]):
            raise ValueError("motion range outside joint limits")
    for test in data.get("mating_tests", []):
        sources(test["source"])
        if test["moving_link"] not in data.get("free_roots", []) or test["socket_link"] not in links or test["requirement"] not in reqs:
            raise ValueError("mating test requires free moving root, known socket and requirement")
        if abs(sum(x*x for x in test["axis"])-1)>1e-6:
            raise ValueError("mating axis must be a unit vector")
        if math.dist(test["start_m"],test["seated_m"])<test["tolerance_m"]:
            raise ValueError("mating test requires a nonzero insertion stroke")
    for bind in data.get("detail_bindings", []):
        if set(bind["shapes"])-set(shape_ids):
            raise ValueError("detail binding references unknown shape")
    index(data["probes"])
    for probe in data["probes"]:
        joint = joints.get(probe["joint"])
        if not joint or joint["kind"] == "fixed" or probe["requirement"] not in reqs:
            raise ValueError("probe references invalid joint/requirement")
        if not joint["limits"][0] <= probe["target"] <= joint["limits"][1]:
            raise ValueError("probe target outside joint limits")
    return data


def validate_grounding(data, source):
    validate(data, GROUNDING)
    images = {x["id"] for x in source["images"]}
    observed = [x["image"] for x in data["image_observations"]]
    if set(observed)!=images or len(observed)!=len(images):
        raise ValueError("grounding must inspect every input image exactly once")
    index(data["parts"])
    for part in data["parts"]:
        if set(part["evidence_images"])-images:
            raise ValueError("grounding part cites unknown image")
    if source.get("dimensions") and data["dimensions_xyz_m"]!=source["dimensions"]["xyz_m"]:
        raise ValueError("grounding changed explicit input dimensions")
    if data["status"]=="ready" and (data["dimensions_xyz_m"] is None or data["questions"]):
        raise ValueError("ready grounding needs resolved dimensions and no unresolved questions")
    if data["status"] == "needs_input" and not data["questions"]:
        raise ValueError("unresolved grounding must state specific questions")
    return data

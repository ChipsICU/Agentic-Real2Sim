"""Photo-specific Piper exterior, built on the repository's Menagerie meshes.

Call after SimulationApp startup, when Isaac's USD Python bindings are available.
The output is a visual kinematic asset. Cable curves follow FK; no rope solver or
PhysX articulation is implied by the presence of a joint hierarchy.
"""

import json
import shutil
import sys
from pathlib import Path

from paths import ASSETS, CONFIGS
HERE = ASSETS / "piper"
REPO = HERE

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import Scene
from . import robots
from .routing import MeshClearance, sample_route, tie_layout

ROOT = "/World/Piper"
XML = REPO / "agilex_piper/piper.xml"
CONFIG = json.loads((CONFIGS / "piper_config.json").read_text())
CAD_DIR = HERE / "cad"
CAD = json.loads((CAD_DIR / "manifest.json").read_text())
CAMERA_FRAME = np.array(CAD["camera_to_tool_mm"])


def camera_point(native_mm):
    return (CAMERA_FRAME[:3, :3] @ np.asarray(native_mm) + CAMERA_FRAME[:3, 3])/1000


CAMERA_PORT = camera_point(CONFIG['camera']['connector']['port_native_mm'])
CAMERA_CABLE_END = camera_point(CONFIG['camera']['connector']['cable_exit_native_mm'])
BRAID_RADIUS = CONFIG['cables']['braid_radius_m']
CABLE_ENVELOPE = CONFIG['cables']['main_radius_m'] + BRAID_RADIUS + .00003


def socket_screw(scene, path, seat, rotation, radius=.0027, height=.0025):
    """Bevelled steel head with an actual recessed hex socket, in local +Z."""
    count = 48
    angle = np.arange(count)*2*np.pi/count
    circle = np.column_stack([np.cos(angle), np.sin(angle)])
    corners = np.column_stack([np.cos(np.arange(7)*np.pi/3), np.sin(np.arange(7)*np.pi/3)])
    hexagon = np.array([corners[i//8]*(1-(i%8)/8)+corners[i//8+1]*((i%8)/8) for i in range(count)])
    rings = [(circle*radius, 0), (circle*radius, height*.78),
             (circle*radius*.88, height), (hexagon*radius*.47, height),
             (hexagon*radius*.47, height*.35)]
    vertices = np.concatenate([np.column_stack([xy, np.full(count,z)]) for xy,z in rings])
    faces = []
    for ring in range(len(rings)-1):
        for i in range(count):
            j=(i+1)%count; a=ring*count; b=a+count
            faces.extend([[a+i,a+j,b+j],[a+i,b+j,b+i]])
    vertices=np.vstack([vertices,[0,0,height*.35]])
    for i in range(count):
        faces.append([4*count+i,4*count+(i+1)%count,len(vertices)-1])
    scene.transform(scene.mesh(path,vertices,faces,'ScrewSteel'),seat,rotation)


def camera_fittings(scene, parent):
    """Keep the STEP placement; fit hardware in its native camera coordinates."""
    rotation=Rotation.from_matrix(CAMERA_FRAME[:3,:3])
    rear_rotation=rotation*Rotation.from_euler('x',180,degrees=True)
    # Populate the lower pair of bracket bores as photographed; leave the upper pair open.
    for i,x in enumerate((-17.14240202,27.85759798)):
        socket_screw(scene,parent+f'/RearMountScrew{i}',camera_point([x,1008.04900602,104.0221554]),rear_rotation)
    scene.box(parent+'/CameraPlugElbow',camera_point([12.87,984.25,120.184]),
              [.012,.005,.008],'CableRubber',.0012,rot=rotation)
    scene.tube(parent+'/CameraPlugStrainRelief',camera_point([7.5,983.9,120.184]),
               CAMERA_CABLE_END,.0025,'CableRubber')
    # Thin bent keeper beside the existing rectangular STEP plug.
    scene.box(parent+'/PlugRetainingTab',camera_point([6.47,993.0,120.184]),
              [.0008,.0165,.004],'ScrewSteel',.0003,rot=rotation)
    scene.box(parent+'/PlugRetainingFoot',camera_point([3.67,1000.8,120.184]),
              [.006,.0008,.004],'ScrewSteel',.0003,rot=rotation)
    socket_screw(scene,parent+'/PlugRetainingScrew',camera_point([2.8,1000.3,120.184]),
                 rotation*Rotation.from_euler('x',90,degrees=True),.0017,.0013)
CAMERA_FACE_ORIGIN = np.array([-31.0, 1001.0])
CAMERA_FACE_SIZE = np.array([73.0, 24.0])


def add_cad_accessories(scene, tool):
    """Native STEP dimensions, with the assembly's camera/bracket placement."""
    parent = tool + "/PhotoAccessories"
    scene.group(parent)
    transform = np.array(CAD["camera_to_tool_mm"])
    for part in CAD["parts"]:
        mesh = np.load(CAD_DIR / part["mesh"])
        uv = None
        if part['name'] in ('DabaiDC1_06', 'DabaiDC1_07', 'DabaiDC1_08'):
            native = (mesh['vertices']*1000-transform[:3, 3]) @ transform[:3, :3]
            if part['name'] != 'DabaiDC1_08':
                uv = (native[:, :2]-CAMERA_FACE_ORIGIN)/CAMERA_FACE_SIZE
        ob = scene.mesh(parent + "/" + part["name"], mesh["vertices"], mesh["faces"],
                        part["material"], normals=mesh["normals"], uv=uv)
        if part["name"] == "DabaiDC1_08":
            # Keep each CAD face a uniform colour, preserving its clean edge.
            # Per-triangle colour cuts make long planar faces look serrated.
            face_ids = mesh["cad_faces"]
            depths = native[mesh["faces"]].mean(axis=1)[:, 2]
            means = np.bincount(face_ids, weights=depths)/np.bincount(face_ids)
            plug_mask = native[mesh['faces']].mean(axis=1)[:,1] < 1001.0
            back = np.flatnonzero((means[face_ids] < 117.0) & ~plug_mask)
            subset = UsdGeom.Subset.CreateGeomSubset(ob, "RearHousing", UsdGeom.Tokens.face,
                                                    back.tolist(), "materialBind")
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(scene.materials["CameraRear"])
            # The native bottom projection is the USB plug, not a silver shell.
            plug = np.flatnonzero(plug_mask)
            subset = UsdGeom.Subset.CreateGeomSubset(ob, "UndersideUSBPlug", UsdGeom.Tokens.face,
                                                    plug.tolist(), "materialBind")
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(scene.materials['CableRubber'])
        ob.GetPrim().SetCustomDataByKey("cadPart", part["name"])
    scene.s.GetPrimAtPath(parent).SetCustomDataByKey("cameraModel", CAD["camera_model"])
    camera_fittings(scene, parent)


def make_textures():
    """Copy the existing labels, and create restrained clean-metal/polymer maps."""
    folder = HERE / "assets/surfaces"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("arm_nameplate", "forearm_nameplate", "joint_badge"):
        shutil.copy2(HERE / f"source_surfaces/{name}.png", folder / f"{name}.png")
    shutil.copy2(REPO / "agilex_piper/LICENSE", HERE / "MENAGERIE_LICENSE")
    rng = np.random.default_rng(20261128)
    for name, rgb, rough in [
        ("silver", (143, 149, 153), 0.34),
        ("polymer", (41, 43, 44), 0.46),
    ]:
        noise = rng.normal(size=(512, 512)).astype(np.float32)
        grain = noise * (0.9 if name == "silver" else 1.3)
        color = np.clip(np.array(rgb) + grain[..., None], 0, 255).astype(np.uint8)
        Image.fromarray(color).save(folder / f"{name}.png")
        Image.fromarray(np.uint8(np.clip(rough + noise * 0.012, 0, 1) * 255)).save(
            folder / f"{name}_rough.png"
        )
        gy, gx = np.gradient(noise * 0.009)
        normal = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        Image.fromarray(np.uint8((normal * 0.5 + 0.5) * 255)).save(
            folder / f"{name}_normal.png"
        )
    # Adjacent white and yellow blocks form one band near the wrist flange.
    warning = Image.new("RGB", (1536, 384), "#eeeeea")
    draw = ImageDraw.Draw(warning)
    split = 816
    draw.rectangle((split, 0, 1535, 383), fill="#e8ae18")
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    title = ImageFont.truetype(font_path, 40)
    small = ImageFont.truetype(font_path, 24)
    cjk = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', 31)
    draw.polygon([(45, 280), (155, 65), (265, 280)], fill="#242526")
    draw.polygon([(65, 268), (155, 90), (245, 268)], fill="#efb521")
    draw.text((145, 160), "!", font=title, fill="#191b1c")
    # The white panel wraps toward increasing angle, opposite the yellow
    # panel. Reverse its text glyphs so they read correctly from outside.
    for position, text, font, color in [
        ((300, 90), 'CAUTION', title, '#181b1c'),
        ((300, 160), 'Keep hands clear', small, '#242526'),
        ((300, 220), 'AGILEX ROBOTICS', small, '#333333'),
    ]:
        bounds = font.getbbox(text)
        glyph = Image.new('RGB', (bounds[2]-bounds[0], bounds[3]-bounds[1]), '#eeeeea')
        ImageDraw.Draw(glyph).text((-bounds[0], -bounds[1]), text, font=font, fill=color)
        warning.paste(glyph.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                      (position[0]+bounds[0], position[1]+bounds[1]))
    draw.text((845, 65), "夹爪/示教器拆下后", font=cjk, fill="#181b1c")
    draw.text((845, 115), "请重新设置零点", font=cjk, fill="#181b1c")
    for i,line in enumerate(('Please reset the zero position', 'after reinstalling the gripper/', 'leader gripper')):
        draw.text((845, 190+42*i), line, font=small, fill='#181b1c')
    warning.save(folder / "wrist_warning.png")
    warning.crop((0, 0, split, 384)).save(folder / "warning_white_front.png")
    warning.crop((split, 0, 1536, 384)).save(folder / "warning_yellow.png")
    # Optical aperture centres/radii from the camera's native STEP cylinders.
    # The front plate stays dark; only these windows reveal the CAD optics.
    size = np.array([2048, 672])
    mask = Image.new('L', tuple(size), 245)
    draw = ImageDraw.Draw(mask)
    for x, y, radius in [(-14.65085694, 1012.34899887, 3.75),
                         (-4.65086467, 1012.33655935, 3.75),
                         (5.34912759, 1012.32411983, 4.0),
                         (25.34911212, 1012.29924078, 5.15)]:
        uv = (np.array([x, y])-CAMERA_FACE_ORIGIN)/CAMERA_FACE_SIZE
        center = np.array([uv[0], 1-uv[1]])*size
        extent = radius/CAMERA_FACE_SIZE*size
        draw.ellipse(tuple(center-extent)+tuple(center+extent), fill=20)
    mask.save(folder/'camera_window_mask.png')


def materials(scene):
    # Preserve the source meshes and nameplate placement; adapt the paint scheme.
    robots.USED.clear()
    robots.PALETTE.update({
        "graphitePaint": (0.32, 0.35, 0.37),
        "gray_mat": (0.025, 0.028, 0.030),
        "dark_gray_mat": (0.015, 0.017, 0.019),
        "darker_gray_mat": (0.012, 0.013, 0.015),
        "black_mat": (0.009, 0.010, 0.012),
        "light_gray_mat": (0.42, 0.44, 0.45),
        "light_medium_gray_mat": (0.34, 0.36, 0.38),
    })
    scene.material("graphitePaint", (0.28, 0.30, 0.32), 0.34, 0.65)
    # Source meshes have no UVs. A flat material avoids undefined normal-map
    # tangents and inconsistent highlights on their black housings.
    scene.material("gray_mat", (0.025, 0.028, 0.030), 0.46, 0.08)
    for name, color, rough, metal in [
        ("CableRubber", (0.008, 0.010, 0.012), 0.57, 0.02),
        ("BraidFleck", (0.035, 0.039, 0.042), 0.62, 0.03),
        ("BlackTie", (0.009, 0.010, 0.012), 0.40, 0.01),
        ("Bracket", (0.018, 0.021, 0.024), 0.34, 0.42),
        ("ScrewSteel", (0.36, 0.38, 0.40), 0.23, 0.88),
        ("RailSteel", (0.33, 0.35, 0.37), 0.32, 0.85),
        ("CameraFace", (0.007, 0.011, 0.014), 0.21, 0.16),
        ("LensGlass", (0.009, 0.024, 0.029), 0.09, 0.38),
        ("LensRim", (0.080, 0.086, 0.089), 0.25, 0.65),
        ("LensInner", (0.002, 0.004, 0.006), 0.13, 0.10),
        ("StatusGreen", (0.05, 0.45, 0.10), 0.24, 0.0),
    ]:
        scene.material(name, color, rough, metal)
    scene.material("CameraRear", (0.015, 0.018, 0.020), 0.38, 0.16)
    scene.material("CameraGlass", (0.004, 0.007, 0.009), 0.16, 0.0)
    glass = UsdShade.Shader.Get(scene.s, "/World/Materials/CameraGlass/Surface")
    reader = UsdShade.Shader.Define(scene.s, '/World/Materials/CameraGlass/WindowUV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    mask = UsdShade.Shader.Define(scene.s, '/World/Materials/CameraGlass/WindowMask')
    mask.CreateIdAttr('UsdUVTexture')
    mask.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./surfaces/camera_window_mask.png')
    mask.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw')
    mask.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('clamp')
    mask.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('clamp')
    mask.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    glass.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(mask.ConnectableAPI(), 'r')
    glass.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    for name, texture in [("WarningWhite", "warning_white_front"), ("WarningYellow", "warning_yellow")]:
        scene.material(name, (0.8, 0.6, 0.1), 0.45, 0.0, f"./surfaces/{texture}.png")


def strap(scene, parent, tie):
    """Wrap one band around both the measured mesh section and its power lead."""
    x, y, z = tie["anchor"]
    name = tie["name"]
    perimeter = np.vstack([tie["perimeter"], tie["perimeter"][0]])
    pts, faces = [], []
    for y, z in perimeter:
        for dx in (-0.0016, 0.0016):
            pts.append([x + dx, y, z])
    for i in range(len(perimeter) - 1):
        j = i * 2
        faces.append([j, j + 1, j + 3, j + 2])
    band = scene.mesh(parent + "/" + name, pts, faces, "BlackTie")
    band.CreateDoubleSidedAttr(True)
    _, cable_y, cable_z = tie["anchor"]
    outside = cable_z-CONFIG["cables"]["main_radius_m"]-0.0008
    scene.box(parent + "/" + name + "Lock", [x, cable_y, outside],
              [0.006, 0.005, 0.003], "BlackTie", 0.0007)
    scene.box(parent + "/" + name + "Tail", [x, cable_y-0.005, outside],
              [0.003, 0.010, 0.0008], "BlackTie", 0.0003)


def wrist_ribbon_layout(model):
    """Rear socket on the forearm cylinder; front socket is native link4_4.

    Reference coordinates are in link4 at joint4=0. Rear controls are converted
    to link3 so their attachment stays fixed when joint4 turns.
    """
    wrist = model.body('link4').id
    rotation = Rotation.from_quat(np.roll(model.body_quat[wrist], -1))
    position = model.body_pos[wrist]

    def forearm(point):
        return position + rotation.apply(point)

    return dict(rear_rotation=rotation, rear_socket=forearm([.0305, 0, -.084]),
                controls=[('link3', forearm(p)) for p in
                          ([.0305, 0, -.0795], [.0345, 0, -.074], [.037, 0, -.065], [.039, 0, -.052])]
                + [('link4', np.array(p)) for p in
                   ([.0365, 0, -.040], [.0325, 0, -.0335], [.0305, 0, -.0305])])


def gripper_rail_faces(model, gid):
    """Identify the thin steel guide component in the combined gripper STL."""
    mid = model.geom_dataid[gid]
    vertices = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]
    vertices = Rotation.from_quat(np.roll(model.geom_quat[gid], -1)).apply(vertices)+model.geom_pos[gid]
    faces = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid]+model.mesh_facenum[mid]]
    welded, inverse = np.unique(np.round(vertices, 7), axis=0, return_inverse=True)
    triangles = inverse[faces]
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    count, labels = connected_components(coo_matrix((np.ones(len(edges)), edges.T),
                                                  shape=(len(welded), len(welded))), directed=False)
    selected = []
    for component in range(count):
        points = welded[labels == component]
        low, high = points.min(0), points.max(0)
        if high[1]-low[1] > .14 and high[0]-low[0] < .008 and low[2] > .061 and high[2] < .067:
            selected.append(component)
    assert len(selected) == 1, f'Expected one gripper guide component, found {selected}'
    return np.flatnonzero(labels[triangles[:, 0]] == selected[0]).tolist()


def accessories(scene, paths, ties, ribbon):
    upper, fore, tool, base = (paths[n] for n in ("link2", "link3", "link6", "base_link"))
    # The supplied machine has black bands and no yellow wrapping tape on its arm.
    for tie in ties:
        strap(scene, paths[tie["body"]], tie)
    scene.box(fore + '/WristRibbonRearSocket', ribbon['rear_socket'], [.005, .010, .009],
              'CableRubber', .0007, rot=ribbon['rear_rotation'])
    add_cad_accessories(scene, tool)
    # The sticker belongs on the cylindrical wrist (link5), behind the
    # gripper flange, rather than around the noncylindrical gripper (link6).
    label = CONFIG["warning_label"]
    for panel in label["panels"]:
        points, uv, faces = [], [], []
        angles = np.linspace(*np.deg2rad(panel["angles_deg"]), 49)
        for i, theta in enumerate(angles):
            for k, axial in enumerate(label["axial_range_m"]):
                points.append([label["radius_m"]*np.cos(theta), axial,
                               label["radius_m"]*np.sin(theta)])
                uv.append([i/(len(angles)-1), k])
            if i:
                j = 2*i
                faces.append([j-2, j-1, j+1, j])
        warning = scene.mesh(paths[label["body"]]+"/"+panel["name"], points, faces, panel["material"], uv=uv)
        warning.CreateDoubleSidedAttr(True)
    # Camera cable supply connector at the base side, independent of the ALOHA frame.
    scene.tube(base + "/CameraSupplySocket", [-0.044, 0, 0.035], [-0.055, 0, 0.035], 0.009, "Bracket")
    scene.tube(base + "/CameraSupplyConnector", [-0.055, 0, 0.035], [-0.080, 0, 0.035], 0.007, "ScrewSteel")
    for i, (x, y) in enumerate([(-0.026, -0.028), (-0.026, 0.028), (0.026, -0.028), (0.026, 0.028)]):
        scene.tube(base + f"/MountBolt{i}", [x, y, 0.007], [x, y, 0.013], 0.0035, "ScrewSteel")


class Piper:
    def __init__(self, stage, create=False):
        self.stage = stage
        self.model = mj.MjModel.from_xml_path(str(XML))
        self.data = mj.MjData(self.model)
        self.ties = tie_layout(self.model, CONFIG)
        self.ribbon_layout = wrist_ribbon_layout(self.model)
        self.clearance = MeshClearance(XML, [("link6", CAD_DIR / part["mesh"]) for part in CAD["parts"]])
        self.paths = {0: ROOT}
        for i in range(1, self.model.nbody):
            self.paths[i] = self.paths[self.model.body_parentid[i]] + "/" + self.model.body(i).name
        self.named_paths = {self.model.body(i).name: self.paths[i] for i in range(1, self.model.nbody)}
        if create:
            scene = Scene(stage)
            scene.group("/World")
            scene.group(ROOT)
            materials(scene)
            self.ops = robots.build_model(scene, ROOT, self.model)
            # The teach-button surround uses the same silver finish as the arm.
            for gid in range(self.model.ngeom):
                mid = self.model.geom_dataid[gid]
                if self.model.geom_group[gid] == 2 and self.model.mesh(mid).name == "link5_6":
                    prim = self.stage.GetPrimAtPath(self.named_paths["link5"]+f"/Geom_{gid}")
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(scene.materials["graphitePaint"])
                if self.model.geom_group[gid] == 2 and self.model.mesh(mid).name == 'link6':
                    mesh = UsdGeom.Mesh.Get(self.stage, self.named_paths['link6']+f'/Geom_{gid}')
                    subset = UsdGeom.Subset.CreateGeomSubset(mesh, 'MetalGuideRails', UsdGeom.Tokens.face,
                                                            gripper_rail_faces(self.model, gid), 'materialBind')
                    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(scene.materials['RailSteel'])
            accessories(scene, self.named_paths, self.ties, self.ribbon_layout)
            cables = CONFIG["cables"]
            for name, radius in [("MainHarness", cables["main_radius_m"]),
                                 ("WristRibbon", cables["ribbon_radius_m"])]:
                scene.wire(ROOT + "/Cables/" + name, np.zeros((96, 3)), radius, "CableRubber")
            # A sparse helical highlight gives the main cable a braided sleeve.
            for i in range(4):
                scene.wire(ROOT + f"/Cables/Braid{i}", np.zeros((400, 3)), BRAID_RADIUS, "BraidFleck")
            for i in range(1, 4):
                scene.wire(ROOT + f"/Cables/Ribbon{i}", np.zeros((96, 3)), cables["ribbon_radius_m"], "CableRubber")
        else:
            self.ops = {}
            for i in range(1, self.model.nbody):
                if self.model.body_jntnum[i]:
                    jid = self.model.body_jntadr[i]
                    suffix = "joint" if self.model.jnt_type[jid] == mj.mjtJoint.mjJNT_HINGE else "jawSlide"
                    attr = "xformOp:rotateZ:joint" if suffix == "joint" else "xformOp:translate:jawSlide"
                    self.ops[jid] = stage.GetPrimAtPath(self.paths[i]).GetAttribute(attr)
        self.curves = {name: UsdGeom.BasisCurves.Get(stage, ROOT + "/Cables/" + name)
                       for name in ("MainHarness", "WristRibbon", "Braid0", "Braid1", "Braid2", "Braid3", "Ribbon1", "Ribbon2", "Ribbon3")}

    def on(self, name, xyz):
        b = self.data.body(name)
        return b.xpos + b.xmat.reshape(3, 3) @ xyz

    def cable_points(self):
        on = self.on
        self.clearance.pose(self.data.qpos)
        # Every tie gets an exact interpolation knot and a straight local run.
        # Keep the power lead on the front (-Z) side across the elbow service loop.
        main = [
            on("base_link", [-0.077, 0, 0.035]),
            on("base_link", [-0.115, -0.040, 0.050]),
            on("link1", [0.070, -0.070, -0.025]),
        ]
        pinned = [0]
        self.tie_sample_indices = []
        for i, tie in enumerate(self.ties):
            if i == 1:
                mid = (self.ties[0]["anchor"]+tie["anchor"])/2
                mid[2] -= 0.0015
                main.append(on("link2", mid))
            if i == 2:
                main.extend([on("link2", [0.285, -0.065, -0.060]),
                             on("link3", [0.045, -0.135, -0.064]),
                             on("link3", [-0.075, -0.025, -0.050])])
            # Link3 runs toward negative local X from elbow to wrist.
            offsets = (0.006, 0, -0.006) if tie["body"] == "link3" else (-0.006, 0, 0.006)
            for dx in offsets:
                if dx == 0:
                    pinned.append(len(main))
                    self.tie_sample_indices.append(len(main)*24)
                main.append(on(tie["body"], tie["anchor"]+[dx, 0, 0]))
        # The braided cable runs continuously through the ties to the camera.
        # There is no separate arm-power cable or branch at joint4.
        cam_end = on("link6", CAMERA_CABLE_END)
        main.extend([on("link3", [-0.158, 0.054, -0.041]),
                     on("link3", [-0.200, 0.060, -0.043]),
                     on("link4", [0.025, 0.045, 0.012]),
                     on("link5", [0.030, 0.028, -0.044]),
                     on("link6", camera_point([-44, 979, 110])),
                     on("link6", camera_point([-30, 991, 120.184])),
                     on("link6", camera_point([-12, 990, 120.184])),
                     on("link6", camera_point([-10, 983.9, 120.184])), cam_end])
        pinned.append(len(main)-1)
        main, pins = sample_route(main, pinned)
        main = self.clearance.project(main, CABLE_ENVELOPE, pins)
        controls = [on(body, point) for body, point in self.ribbon_layout['controls']]
        spine, _ = sample_route(controls)
        rear_width = self.data.body('link3').xmat.reshape(3, 3) @ self.ribbon_layout['rear_rotation'].apply([0, 1, 0])
        front_width = self.data.body('link4').xmat.reshape(3, 3)[:, 1]
        blend = np.linspace(0, 1, len(spine))[:, None]
        width = (1-blend)*rear_width + blend*front_width
        tangent = np.gradient(spine, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        width -= tangent * np.sum(width*tangent, axis=1, keepdims=True)
        width /= np.linalg.norm(width, axis=1, keepdims=True)
        self.ribbon_endpoints = {}
        self.ribbon_exposed = {}
        result = {'MainHarness': main}
        for i, name in enumerate(('WristRibbon', 'Ribbon1', 'Ribbon2', 'Ribbon3')):
            line = spine + (i-1.5)*CONFIG['cables']['ribbon_pitch_m']*width
            # Tips enter their sockets; clearance applies to the exposed cable.
            tip_distance = np.minimum(np.linalg.norm(line-line[0], axis=1), np.linalg.norm(line-line[-1], axis=1))
            terminal = np.flatnonzero(tip_distance < .002)
            self.ribbon_endpoints[name] = line[[0, -1]].copy()
            self.ribbon_exposed[name] = tip_distance >= .002
            result[name] = self.clearance.project(line, CONFIG['cables']['ribbon_radius_m'], terminal)
        return result

    def set_pose(self, q_deg, jaw=None, time=Usd.TimeCode.Default()):
        q = np.deg2rad(q_deg)
        low, high = self.model.jnt_range[:6].T
        if not np.all((q >= low-2e-6) & (q <= high+2e-6)):
            raise ValueError("Pose exceeds source PiPER joint limits")
        q = np.clip(q, low, high)  # FloatSlider rounds its degree endpoints to float32.
        jaw = CONFIG["jaw_half_travel_m"] if jaw is None else float(jaw)
        if not 0 <= jaw <= 0.035:
            raise ValueError("Finger half-travel must be in [0, 0.035] metres")
        self.data.qpos[:] = [*q, jaw, -jaw]
        mj.mj_kinematics(self.model, self.data)
        for jid, op in self.ops.items():
            value = self.data.qpos[self.model.jnt_qposadr[jid]]
            axis = self.model.jnt_axis[jid]
            value = (float(np.rad2deg(value)*axis[2])
                     if self.model.jnt_type[jid] == mj.mjtJoint.mjJNT_HINGE
                     else Gf.Vec3d(*map(float, axis*value)))
            op.Set(value, time)
        points = self.cable_points()
        main = points["MainHarness"]
        u = np.linspace(0, len(main)-1, 400)
        fine = np.column_stack([np.interp(u, np.arange(len(main)), main[:, i]) for i in range(3)])
        tangent = np.gradient(fine, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        reference = np.tile([0.0, 0.0, 1.0], (len(fine), 1))
        reference[np.abs(tangent[:, 2]) > 0.92] = [0, 1, 0]
        a = np.cross(tangent, reference)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        b = np.cross(tangent, a)
        phase = np.linspace(0, 2*np.pi*75, len(fine))
        for i in range(4):
            theta = (phase if i % 2 else -phase) + i*np.pi/2
            points[f"Braid{i}"] = fine + CONFIG["cables"]["main_radius_m"] * (
                np.cos(theta)[:, None]*a + np.sin(theta)[:, None]*b)
        for name, pts in points.items():
            curve = self.curves[name]
            curve.GetCurveVertexCountsAttr().Set([len(pts)], time)
            curve.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(pts, dtype=np.float32)), time)
            radius = float(curve.GetWidthsAttr().Get()[0]) * 0.5
            curve.CreateExtentAttr().Set([Gf.Vec3f(*map(float, pts.min(0)-radius)),
                                         Gf.Vec3f(*map(float, pts.max(0)+radius))], time)
        return points


def build_asset(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    robot = Piper(stage, create=True)
    robot.set_pose(CONFIG["photo_pose_deg"])
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetPrimAtPath(ROOT).SetCustomDataByKey("modeling", {
        "source": "MuJoCo Menagerie agilex_piper",
        "mode": "Visual kinematics; no PhysX articulation or cable dynamics",
        "reference": "User photographs in references/photos, November 2026",
        "accessories": "Orbbec Dabai DC1 and M-COMA-340012-B from supplied STEP",
    })
    stage.GetRootLayer().Save()
    return robot

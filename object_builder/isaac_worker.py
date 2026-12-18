"""Optional Isaac 6.2 adapter. No project/external asset or model imports.

It compiles agent-authored triangles, renders views, and measures explicitly
requested joint-drive probes. Only this process imports simulator dependencies.
"""
import argparse
import math
from pathlib import Path
import shutil
import sys
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from object_builder.io_utils import digest, read, verify, write
from object_builder.contracts import validate, SPEC


def compile_object(spec, geometry, path, physics):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Sdf, Gf
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Object")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z"); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    properties = {p["id"]: p for p in spec["properties"]}
    material_specs = {m["id"]: m for m in spec["materials"]}
    from object_builder.usd_materials import compile_material
    materials = {}
    for link in spec["links"]:
        xf = UsdGeom.Xform.Define(stage, "/Object/Links/" + link["id"])
        xf.AddTranslateOp().Set(Gf.Vec3d(*link["origin_m"]))
        if physics:
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
            if any(t['moving_link']==link['id'] for t in spec.get('mating_tests',[])):
                rb=PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim())
                rb.CreateDisableGravityAttr(True)
                rb.CreateSolverPositionIterationCountAttr(32)
                rb.CreateSolverVelocityIterationCountAttr(8)
                rb.CreateSleepThresholdAttr(0.)
            UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(float(properties[link["mass_property"]]["value"]))
            mat = UsdShade.Material.Define(stage, "/Object/Contact/" + link["id"])
            contact = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            mu = float(properties[link["friction_property"]]["value"])
            contact.CreateStaticFrictionAttr(mu); contact.CreateDynamicFrictionAttr(mu)
            contact.CreateRestitutionAttr(0.)
        for record in geometry["meshes"]:
            if record["link"] != link["id"]:
                continue
            mesh = UsdGeom.Mesh.Define(stage, str(xf.GetPath()) + "/" + record["id"])
            mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in record["vertices_m"]])
            mesh.CreateFaceVertexCountsAttr([3] * len(record["triangles"]))
            mesh.CreateFaceVertexIndicesAttr([i for f in record["triangles"] for i in f])
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(record.get("role") != "collision")
            if record.get("role") == "collision":
                mesh.MakeInvisible()
            if record.get("normals"):
                mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in record["normals"]])
                mesh.SetNormalsInterpolation("vertex")
            if record.get("uv"):
                uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                uv.Set([Gf.Vec2f(*v) for v in record["uv"]])
            if "colors_srgb" in record:
                colors = [[v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in rgb] for rgb in record["colors_srgb"]]
                mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set([Gf.Vec3f(*rgb) for rgb in colors])
            # One material contains both PreviewSurface and MDL terminals.
            key = (record["material"], str(record.get("texture_files")), record.get("texture_file"), bool(record.get("colors_srgb")))
            if key not in materials:
                materials[key] = compile_material(stage, "/Object/Materials/m"+str(len(materials)), material_specs[record["material"]], record)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[key])
            if physics and record["collision"] == "convex":
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                contact_api = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
                contact_api.CreateContactOffsetAttr(.0001); contact_api.CreateRestOffsetAttr(0.)
                UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(mat, materialPurpose="physics")
    if physics:
        link_map = {x["id"]: x for x in spec["links"]}
        if spec["fixed_base"]:
            fixed = UsdPhysics.FixedJoint.Define(stage, "/Object/Joints/FixedBase")
            fixed.CreateBody1Rel().SetTargets(["/Object/Links/" + spec["base"]])
            # Fix at its authored pose, not at the world origin.
            fixed.CreateLocalPos0Attr(Gf.Vec3f(*link_map[spec["base"]]["origin_m"]))
            art_prim = fixed.GetPrim()
        else:
            art_prim = root.GetPrim()
        if spec["joints"]:
            UsdPhysics.ArticulationRootAPI.Apply(art_prim)
            art = PhysxSchema.PhysxArticulationAPI.Apply(art_prim)
            art.CreateEnabledSelfCollisionsAttr(False)
            art.CreateSolverPositionIterationCountAttr(16)
            art.CreateSolverVelocityIterationCountAttr(4)
        for item in spec["joints"]:
            path = "/Object/Joints/" + item["id"]
            if item["kind"] == "fixed":
                joint = UsdPhysics.FixedJoint.Define(stage, path)
            else:
                cls = UsdPhysics.RevoluteJoint if item["kind"] == "revolute" else UsdPhysics.PrismaticJoint
                joint = cls.Define(stage, path)
                joint.CreateAxisAttr(item["axis"])
                factor = 180/math.pi if item["kind"] == "revolute" else 1.
                joint.CreateLowerLimitAttr(float(item["limits"][0]*factor))
                joint.CreateUpperLimitAttr(float(item["limits"][1]*factor))
            for suffix, name in (("0", "parent"), ("1", "child")):
                getattr(joint, "CreateBody" + suffix + "Rel")().SetTargets(["/Object/Links/" + item[name]])
                local = [item["pivot_m"][i]-link_map[item[name]]["origin_m"][i] for i in range(3)]
                getattr(joint, "CreateLocalPos" + suffix + "Attr")().Set(Gf.Vec3f(*local))
            joint.CreateCollisionEnabledAttr(False)
    root.GetPrim().CreateAttribute("objectBuilder:sourceSpecSha256", Sdf.ValueTypeNames.String, custom=True)
    stage.GetRootLayer().Save()
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reopen", type=Path)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--visual-only", action="store_true")
    parser.add_argument("--probe-view")
    parser.add_argument("--background", type=Path, help="Optional context USD, referenced relative to the validation output")
    parser.add_argument("--background-prim", default="/World/Base")
    args = parser.parse_args()
    bundle, out = args.bundle.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "FAIL", "level": "simulator", "images": [], "probes": [],
              "python_executable": sys.executable, "python_prefix": sys.prefix,
              "real_world": "NOT_EVALUATED", "final_evaluation": "NOT_EVALUATED",
              "task_scope": "Declared joint-coordinate probes and force/torque connector fixtures, each with its own scope; no grasp, latch, electrical or robot execution",
              "physics_assumptions": ["Convex hull collision per declared part", "Inertia derived by PhysX from declared collider and mass",
                                      "Equal static/dynamic friction, zero restitution", "Articulation self collision disabled"],
              "worker_sha256": digest(Path(__file__))}
    app = None
    from object_builder.simulator_lock import simulator_lock
    guard=simulator_lock();guard.__enter__()
    try:
        verify(bundle)
        spec, geometry = read(bundle / "object.json"), read(bundle / "geometry.json")
        validate(spec, SPEC)
        report["object_sha256"] = digest(bundle / "object.json")
        properties = {p["id"]: p for p in spec["properties"]}
        missing = [link["id"] + ":" + field for link in spec["links"]
                   for field in ("mass_property", "friction_property") if properties[link[field]]["value"] is None]
        missing += [link["id"] + ":collision" for link in spec["links"] if not any(s["collision"] == "convex" for s in link["shapes"])]
        physics = not missing and not args.visual_only
        report["physics_blockers"] = missing
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": not args.gui, "multi_gpu": False, "renderer": "RayTracedLighting"})
        import numpy as np
        from PIL import Image
        import omni.usd, omni.kit.app, omni.replicator.core as rep
        from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, PhysxSchema, Gf, Sdf
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.experimental.utils.backend import use_backend
        import isaacsim.core.experimental.utils.app as app_utils
        kit = omni.kit.app.get_app()
        report["kit_version"] = kit.get_build_version()
        if not report["kit_version"].startswith("110.4"):
            raise RuntimeError("adapter requires Isaac 6.2 / Kit 110.4")
        kit.get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.experimental.rtx", True)
        from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
        object_path = out / "object.usda"
        for directory in ("labels", "textures"):
            if (bundle / directory).is_dir():
                shutil.copytree(bundle/directory,out/directory,dirs_exist_ok=True)
        if args.reopen:
            prior = Usd.Stage.Open(str(args.reopen.resolve()))
            attr = prior.GetDefaultPrim().GetAttribute("objectBuilder:sourceSpecSha256")
            if not attr or attr.Get() != report["object_sha256"]:
                raise ValueError("reopened USD does not match candidate")
            shutil.copyfile(args.reopen, object_path)
            report["mode"] = "independent_reopen"
        else:
            authored = compile_object(spec, geometry, object_path, physics)
            authored.GetDefaultPrim().GetAttribute("objectBuilder:sourceSpecSha256").Set(report["object_sha256"])
            authored.GetRootLayer().Save()
            report["mode"] = "compile"
            del authored
        report["usd_sha256"] = digest(object_path)
        measured_stage = Usd.Stage.Open(str(object_path))
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(measured_stage.GetDefaultPrim()).ComputeAlignedBox()
        report["usd_bounds_m"] = [list(box.GetMin()), list(box.GetMax())]
        from object_builder.usd_materials import asset_dependencies
        report["texture_assets"] = {name:digest(out/name) for name in asset_dependencies(geometry)}
        del measured_stage
        # The portable object contains no validation floor, lights or cameras.
        # They belong to this independent studio layer only.
        studio_path = out / "studio.usda"
        studio = Usd.Stage.CreateNew(str(studio_path))
        UsdGeom.SetStageUpAxis(studio, "Z"); UsdGeom.SetStageMetersPerUnit(studio, 1.)
        studio.SetDefaultPrim(UsdGeom.Xform.Define(studio, "/World").GetPrim())
        studio.SetStartTimeCode(0.); studio.SetEndTimeCode(1000000.)
        studio.SetTimeCodesPerSecond(240.)
        UsdGeom.Xform.Define(studio, "/World/Object").GetPrim().GetReferences().AddReference("object.usda")
        if args.background:
            import os
            ref=os.path.relpath(args.background.resolve(),out)
            UsdGeom.Xform.Define(studio,'/World/Context').GetPrim().GetReferences().AddReference(ref,args.background_prim)
            report['context_scene_sha256']=digest(args.background)
        lo, hi = np.array(geometry["bounds_m"], dtype=float)
        centre = (lo+hi)/2
        radius = max(float(np.linalg.norm(hi-lo)), .05)
        scene = UsdPhysics.Scene.Define(studio, "/World/Physics")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1)); scene.CreateGravityMagnitudeAttr(9.81)
        floor = UsdGeom.Cube.Define(studio, "/World/Floor")
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set(Gf.Vec3d(float(centre[0]), float(centre[1]), float(lo[2]-.02)))
        floor.AddScaleOp().Set(Gf.Vec3f(radius*6, radius*6, .04))
        floor.CreateDisplayColorAttr([Gf.Vec3f(.12,.14,.17)])
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        dome = UsdLux.DomeLight.Define(studio, "/World/Ambient"); dome.CreateIntensityAttr(650.)
        light = UsdLux.DistantLight.Define(studio, "/World/Key"); light.CreateIntensityAttr(1800.)
        light.AddRotateXYZOp().Set(Gf.Vec3f(25,-30,-30))
        camera_prim = UsdGeom.Camera.Define(studio, "/World/Camera")
        camera_prim.CreateFocalLengthAttr(24.); camera_prim.CreateHorizontalApertureAttr(24.)
        camera_prim.CreateVerticalApertureAttr(18.); camera_prim.CreateClippingRangeAttr((.001,1000.))
        studio.GetRootLayer().Save(); del studio
        omni.usd.get_context().open_stage(str(studio_path))
        stage = omni.usd.get_context().get_stage()
        if spec.get('render_profile')=='transmissive':
            import carb
            for setting in ('/rtx/pathtracing/maxBounces','/rtx/pathtracing/maxSpecularAndTransmissionBounces','/rtx/raytracing/maxSpecularAndTransmissionBounces'):
                carb.settings.get_settings().set(setting,12)
        report['render_profile']=spec.get('render_profile','default')
        camera = RtxCamera("/World/Camera", tick_rate=0.)
        sensor = CameraSensor(camera, resolution=(540,720), annotators=["rgba"])

        def pose(direction, target=None, extent=None, explicit=None):
            target = centre if target is None else np.asarray(target, dtype=float)
            size = hi-lo if extent is None else np.asarray(extent)
            cam = UsdGeom.Camera(stage.GetPrimAtPath("/World/Camera"))
            if explicit:
                eye=np.asarray(explicit['eye_m']);target=np.asarray(explicit['target_m']);up=explicit['up']
                cam.GetFocalLengthAttr().Set(explicit['focal_length_mm'])
                sw,sh=explicit.get('source_size_px',[720,540])
                aperture=explicit['horizontal_aperture_mm']*max(1.,4*sh/(3*sw))
                cam.GetHorizontalApertureAttr().Set(aperture)
                cam.GetVerticalApertureAttr().Set(aperture*.75)
            else:
                cam.GetFocalLengthAttr().Set(24.);cam.GetHorizontalApertureAttr().Set(24.);cam.GetVerticalApertureAttr().Set(18.)
                tangent = min(cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get())/(2*cam.GetFocalLengthAttr().Get())
                distance = max(float(np.linalg.norm(size))/2, .0025) / np.sin(np.arctan(tangent)) * 1.12
                direction = np.asarray(direction, dtype=float)
                eye = target + distance*direction/np.linalg.norm(direction);up=[0,0,1]
            matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse()
            q = matrix.ExtractRotationQuat()
            camera.camera.set_world_poses(positions=np.array([eye], dtype=float),
                orientations=np.array([[q.GetReal(), *q.GetImaginary()]], dtype=float))

        image_stats = []
        report["camera_views"] = []
        def capture(name, evidence=True):
            from object_builder.isaac_cable import update_cables
            if not name.startswith('mating-'): report['cables']=update_cables(stage,geometry)
            for _ in range(8):
                RenderingManager.render()
            for _ in range(4):
                rep.orchestrator.step(rt_subframes=8, delta_time=0., pause_timeline=False)
                RenderingManager.render()
            data, _ = sensor.get_data("rgba")
            if data is None:
                raise RuntimeError("RTX returned no image")
            rgb = data.numpy()[:,:,:3].copy()
            Image.fromarray(rgb).save(out / name)
            if evidence: report["images"].append(name)
            image_stats.append(float(rgb.std()))
            cam = UsdGeom.Camera(stage.GetPrimAtPath("/World/Camera"))
            transform = cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            inv = transform.GetInverse()
            projected = []
            for x in (lo[0],hi[0]):
                for y in (lo[1],hi[1]):
                    for z in (lo[2],hi[2]):
                        point = inv.Transform(Gf.Vec3d(float(x),float(y),float(z)))
                        depth = -point[2]
                        projected.append([float(point[0]/max(depth,1e-12)*2*cam.GetFocalLengthAttr().Get()/cam.GetHorizontalApertureAttr().Get()),
                                          float(point[1]/max(depth,1e-12)*2*cam.GetFocalLengthAttr().Get()/cam.GetVerticalApertureAttr().Get()), float(depth)])
            report["camera_views"].append({"image":name,"world_matrix": [list(row) for row in transform],
                "focal_length_mm":cam.GetFocalLengthAttr().Get(),"projected_bbox_corners_ndc":projected,
                "whole_object_in_frame":all(abs(p[0])<1 and abs(p[1])<1 and p[2]>0 for p in projected)})

        movable = [j for j in spec["joints"] if j["kind"] != "fixed"]
        articulation = None
        rigid = None
        if physics:
            if movable:
                artpath = "/World/Object/Joints/FixedBase" if spec["fixed_base"] else "/World/Object"
                articulation = Articulation(artpath)
            else:
                rigid = RigidPrim(["/World/Object/Links/" + link["id"] for link in spec["links"]])
        mating_bodies={}
        if physics:
            for test in spec.get('mating_tests',[]):
                body=RigidPrim('/World/Object/Links/'+test['moving_link'],
                    contact_filter_paths=['/World/Object/Links/'+test['socket_link']],max_contact_count=2048)
                body.set_enabled_contact_tracking(True)
                mating_bodies[test['id']]=body
        SM.enable_fabric(True); SM.set_physics_dt(1/240)
        pose([1.1,-1.5,1.1])
        app_utils.play(commit=True)
        for _ in range(12):
            app.update()
        global_views = [("front.png", [.1,-1.9,.25]), ("threequarter.png", [1.1,-1.5,1.1]),
                        ("rear.png", [-.1,1.9,.25]), ("top.png", [.01,-.15,2.]),
                        ("left.png", [-2.,-.1,.15]), ("right.png", [2.,-.1,.15]),
                        ("bottom.png", [.01,-.15,-2.]), ("opposite.png", [-1.1,1.5,1.1])]
        if args.probe_view: global_views=[]
        for name, direction in global_views:
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Floor")).GetVisibilityAttr().Set("invisible" if direction[2]<0 else "inherited")
            pose(direction); capture(name)
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Floor")).GetVisibilityAttr().Set("inherited")
        report["inspection_views"] = []
        for view in spec.get("views", []):
            if args.probe_view and view["id"]!=args.probe_view: continue
            positions = view.get("joint_positions", [])
            if positions and articulation is None:
                from object_builder.kinematics import link_transforms
                matrices=link_transforms(spec,{p['joint']:p['position'] for p in positions})
                for link,matrix in matrices.items():
                    xf=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Object/Links/'+link))
                    xf.ClearXformOpOrder();xf.AddTransformOp().Set(Gf.Matrix4d(matrix.T.tolist()))
                actual_positions={p['joint']:p['position'] for p in positions}
            actual_positions = {}
            if articulation is not None:
                with use_backend("tensor", raise_on_fallback=True):
                    names = list(articulation.dof_names)
                    q = np.zeros((1, len(names)))
                    for position in positions:
                        q[0, names.index(position["joint"])] = position["position"]
                    articulation.set_dof_positions(q)
                    articulation.set_dof_velocities(np.zeros_like(q))
                    SM.get_physics_simulation_view().update_articulations_kinematic()
                    # Commit the new transforms to Fabric before RTX capture.
                    # A tensor readback alone can report the requested joint
                    # value while rendering still shows the previous pose.
                    SM.step(update_fabric=True)
                    actual = articulation.get_dof_positions().numpy()[0]
                    actual_positions = dict(zip(names, map(float, actual)))
            hide_floor = view["direction"][2] < 0
            if hide_floor:
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/Floor")).MakeInvisible()
            for link in spec['links']:
                prim=UsdGeom.Imageable(stage.GetPrimAtPath('/World/Object/Links/'+link['id']))
                prim.GetVisibilityAttr().Set('inherited' if not view.get('visible_links') or link['id'] in view['visible_links'] else 'invisible')
            pose(view["direction"], view["center_m"], view["size_m"],view.get('camera'))
            name = "detail-" + view["id"] + ".png"
            capture(name)
            report["inspection_views"].append({**view, "image": name,
                "floor_hidden":hide_floor,
                "actual_joint_positions": actual_positions,
                "scope": "posed visual inspection only; does not validate dimensions, dynamics or contact"})
            if hide_floor:
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/Floor")).MakeVisible()
        for link in spec['links']:
            UsdGeom.Imageable(stage.GetPrimAtPath('/World/Object/Links/'+link['id'])).MakeVisible()
        if physics and spec.get('mating_tests'):
            from object_builder.isaac_mating import run_mating
            target=spec['mating_tests'][0]['seated_m']
            axis=np.asarray(spec['mating_tests'][0]['axis'])
            up=np.array([0.,0.,1.]) if abs(axis[2])<.9 else np.array([0.,1.,0.])
            direction=-1.7*axis+np.cross(axis,up)+.7*up
            floor_hidden=bool(direction[2]<0)
            if floor_hidden:
                UsdGeom.Imageable(stage.GetPrimAtPath('/World/Floor')).MakeInvisible()
            pose(direction,target,[.085,.085,.09])
            mating=run_mating(spec,stage,out,lambda name:capture(name,evidence=False),geometry,mating_bodies)
            if floor_hidden:
                UsdGeom.Imageable(stage.GetPrimAtPath('/World/Floor')).MakeVisible()
            report['mating_capture_floor_hidden']=floor_hidden
            report['probes'].extend(mating)
            report['images'].extend(t['hold_image'] for p in mating for t in p['trials'] if t.get('hold_image'))
            for test in spec['mating_tests']:
                frames=sorted(out.glob('mating-'+test['id']+'-*.png'))
                report['images'].extend(p.name for p in frames[::max(1,len(frames)//5)])
        if spec.get('motions'):
            from object_builder.isaac_motion import record_motions
            report['motions']=record_motions(spec,geometry,stage,out,pose,capture,articulation)
            for motion in report['motions']:report['images'].extend(motion['keyframes'])
        if physics:
            with use_backend("tensor", raise_on_fallback=True):
                if articulation:
                    names = list(articulation.dof_names)
                    report["dof_names"] = names
                    for probe in spec["probes"]:
                        idx = names.index(probe["joint"])
                        # Independent initial state per probe; all subsequent
                        # movement is driven by bounded applied effort in PhysX.
                        articulation.set_dof_positions(np.zeros((1,len(names))))
                        articulation.set_dof_velocities(np.zeros((1,len(names))))
                        SM.get_physics_simulation_view().update_articulations_kinematic()
                        trajectory = []
                        steps = int(probe["duration_s"]*240)
                        for _ in range(steps):
                            q = articulation.get_dof_positions().numpy()[0]
                            v = articulation.get_dof_velocities().numpy()[0]
                            effort = np.zeros((1,len(names)))
                            effort[0,idx] = np.clip(probe["stiffness"]*(probe["target"]-q[idx])-probe["damping"]*v[idx],
                                                    -probe["max_force"], probe["max_force"])
                            articulation.set_dof_efforts(effort)
                            SM.step(update_fabric=True)
                            after = articulation.get_dof_positions().numpy()[0]
                            row = [SM.get_num_physics_steps(), SM.get_simulation_time(), float(after[idx]), float(effort[0,idx])]
                            trajectory.append(row)
                        values = np.asarray(trajectory)
                        settled_error = float(np.max(np.abs(values[-24:,2]-probe["target"])))
                        passed = bool(np.isfinite(values).all() and settled_error <= probe["tolerance"] and
                                      np.all(np.diff(values[:,0]) == 1))
                        record = {"id": probe["id"], "requirement": probe["requirement"], "joint": probe["joint"],
                                  "passed": passed, "target": probe["target"], "final": float(values[-1,2]),
                                  "settled_error": settled_error, "tolerance": probe["tolerance"], "steps": steps,
                                  "scope": "effort-driven joint coordinate only"}
                        report["probes"].append(record)
                        write(out / (probe["id"] + "-trajectory.json"), {"columns": ["step","time_s","coordinate_rad_or_m","applied_Nm_or_N"], "samples": trajectory})
                        pose([1.1,-1.5,1.1]); capture(probe["id"] + ".png")
                else:
                    for _ in range(240):
                        SM.step(update_fabric=True)
                    position, _ = rigid.get_world_poses()
                    report["body_pose_finite"] = bool(np.isfinite(position.numpy()).all())
            report["actual_physics_engine"] = SM.get_active_physics_engine()
            report["physics_status"] = ("PASS" if all(p["passed"] for p in report["probes"]) else "FAIL") if report["probes"] else "SMOKE_ONLY"
        else:
            report["physics_status"] = "BLOCKED_UNKNOWN_PROPERTIES"
        report["checks"] = {"nonconstant_images": all(x > 5 for x in image_stats),
                            "global_views_in_frame":all(v["whole_object_in_frame"] for v in report["camera_views"][:len(global_views)]),
                            "usd_matches_compiled_bounds":bool(np.allclose(report["usd_bounds_m"],geometry["bounds_m"],atol=1e-6,rtol=0)),
                            "physics_engine": not physics or report.get("actual_physics_engine") == "physx",
                            "probe_results": all(p["passed"] for p in report["probes"]),
                            "body_pose_finite": report.get("body_pose_finite", True)}
        report["image_standard_deviations"] = image_stats
        report["status"] = ("PASS" if physics else "PARTIAL") if all(report["checks"].values()) else "FAIL"
        write(out / "report.json", report)
        if args.gui:
            while app.is_running():
                app.update()
    except Exception:
        report.update(status="FAIL", error=traceback.format_exc())
        traceback.print_exc()
    finally:
        write(out / "report.json", report)
        print(json_summary(report), flush=True)
        if app:
            app.close()
        guard.__exit__(None,None,None)
    if report["status"] == "FAIL":
        raise SystemExit(2)


def json_summary(report):
    import json
    return json.dumps({k: report[k] for k in ("status", "images", "probes")}, ensure_ascii=False)


if __name__ == "__main__":
    main()

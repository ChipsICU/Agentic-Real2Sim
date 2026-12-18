"""Render a closed-door inspection and check scene-dependent robot reflections."""
import json
from pathlib import Path
import numpy as np


def inspect(output, app):
    import cv2
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, UsdShade, Gf
    from envs.common.rendering import configure_rendering, capture_state
    from envs.common.playback import disable_physics
    from envs.common.scene import transform, matrix
    from envs.common.recorded_motion import author_frame
    from robots.split_aloha.attachments import CableBindings
    from .scene import DOOR, MICROWAVE

    output = Path(output)
    report = json.loads((output / 'report.json').read_text())
    states = np.load(output / 'visual_states.npz')
    omni.usd.get_context().open_stage(str(output / 'replay.usda'))
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    disable_physics(stage)
    configure_rendering(report['config']['rendering'])
    # Use the final measured robot pose. Inspect at a lower, oblique view where
    # the reflected robot lies in the glass, with no robot directly in the ROI.
    author_frame(stage, states['link_paths'].tolist(), states['link_world'][-1])
    stage.GetPrimAtPath(DOOR).GetAttribute('xformOp:rotateZ').Set(0.)
    stage.GetPrimAtPath(DOOR).GetAttribute('xformOp:rotateZ').Set(0., 0)
    CableBindings(stage).update()
    cam = UsdGeom.Camera.Define(stage, '/World/ReflectionInspection')
    pose = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, -.5, .87),
                                Gf.Vec3d(-.03, .01, .90), Gf.Vec3d(0, 0, 1)).GetInverse()
    transform(stage, str(cam.GetPath()), np.asarray(pose).T)
    cam.CreateFocalLengthAttr(35.)
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateVerticalApertureAttr(27.)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    product = rep.create.render_product(str(cam.GetPath()), (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach(product)
    for _ in range(8):
        app.update()
    target = output / 'reflections'
    target.mkdir(exist_ok=True)
    robot = UsdGeom.Imageable(stage.GetPrimAtPath('/World/Robot'))
    glass = UsdShade.Shader.Get(stage, MICROWAVE + '/Materials/TaskWindowCoating/Surface')
    original = report['config']['appearance']['window_specular']
    images = {}
    for visible, reflection in [(True, original), (False, original), (True, 0.), (False, 0.)]:
        name = ('robot' if visible else 'no_robot') + ('_reflection' if reflection else '_no_reflection')
        robot.CreateVisibilityAttr(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
        glass.GetInput('specularColor').Set(Gf.Vec3f(reflection))
        capture_state()
        images[name] = np.asarray(rgb.get_data())[..., :3].copy()
        cv2.imwrite(str(target / (name + '.png')), cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR))
    rgb.detach(product)
    product.destroy()
    # Project the central glass surface, excluding edges and the direct arm.
    glass_pose = matrix(stage, DOOR)
    world_to_camera = np.linalg.inv(np.asarray(pose).T)
    points = np.array([[x, -.016, z, 1] for x, z in
                       [(.05, .065), (.29, .065), (.29, .18), (.05, .18)]])
    camera_points = (world_to_camera @ glass_pose @ points.T).T
    pixel = np.column_stack([480 + 960 * 35 / 36 * camera_points[:, 0] / -camera_points[:, 2],
                             360 - 720 * 35 / 27 * camera_points[:, 1] / -camera_points[:, 2]])
    mask = np.zeros((720, 960), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(pixel).astype(np.int32), 1)
    delta = ((images['robot_reflection'].astype(float) - images['robot_no_reflection']) -
             (images['no_robot_reflection'].astype(float) - images['no_robot_no_reflection']))
    magnitude = np.mean(np.abs(delta), axis=2)
    heat = np.clip(magnitude * 8, 0, 255).astype(np.uint8)
    cv2.imwrite(str(target / 'robot_reflection_difference.png'), heat)
    metrics = dict(camera='ReflectionInspection', method='Difference of robot-visible/hidden with reflection enabled/disabled',
                   masked_mean_delta=float(magnitude[mask > 0].mean()),
                   masked_fraction_over_3=float(np.mean(magnitude[mask > 0] > 3)),
                   window_specular=original,
                   note='Scene-dependent light transport check; no reflection texture is used.')
    (target / 'report.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print('REFLECTION_INSPECTION', metrics, flush=True)

"""Playback-only USD overrides; source robot assets remain untouched."""


def disable_physics(stage):
    """Disable constraints as well as bodies before starting the USD timeline."""
    from pxr import UsdPhysics, PhysxSchema

    counts = dict(joints=0, rigid_bodies=0, colliders=0, articulations=0, scenes=0)
    scenes = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
            counts['joints'] += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            counts['rigid_bodies'] += 1
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            counts['colliders'] += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateArticulationEnabledAttr(False)
            counts['articulations'] += 1
        if prim.IsA(UsdPhysics.Scene):
            scenes.append(prim)
    for prim in scenes:
        prim.SetActive(False)
        counts['scenes'] += 1
    return counts


def prepare_view(episode, overview=False, rendering=None):
    import omni.usd
    import omni.timeline
    from omni.kit.viewport.utility import get_active_viewport
    from envs.common.rendering import configure_rendering

    # Stop before opening a stage: persisted UI state may have playback enabled.
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    omni.usd.get_context().open_stage(str(episode.resolve() / "replay.usda"))
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    disabled = disable_physics(stage)
    # Match the exposure/display transform of the exported videos. USD does not
    # contain these application settings, so loading the layer alone is darker.
    configure_rendering(rendering or {}, quality="interactive")
    viewport = get_active_viewport()
    viewport.camera_path = "/World/Overview" if overview else "/World/RecordedCamera"
    print(f"Replay ready: {viewport.camera_path}; physics disabled: {disabled}", flush=True)
    return timeline

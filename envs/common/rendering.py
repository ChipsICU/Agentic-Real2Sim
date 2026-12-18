"""Shared native-resolution rendering for exports and interactive views.

Old episode configs retain exposure, but cannot silently lower export quality.
Use an explicit capture subframe override for quick diagnostic renders.
"""

CAPTURE_SUBFRAMES = 32
LIVE_SUBFRAMES = 4
MAX_SUBFRAMES = 256
CAPTURE_REVISION = "native-dlaa-accumulation-v6"
_ACTIVE_OVERRIDES = {}
_ACTIVE_QUALITY = "offline"
RENDER_OPTIONS = {
    "iso": "/rtx/post/tonemap/filmIso",
    "f_number": "/rtx/post/tonemap/fNumber",
    "shutter": "/rtx/post/tonemap/cameraShutter",
    "whitepoint": "/rtx/post/tonemap/whitepoint",
    "path_tracing_spp": "/rtx/pathtracing/spp",
    "path_tracing_total_spp": "/rtx/pathtracing/totalSpp",
    "direct_samples": "/rtx/directLighting/sampledLighting/samplesPerPixel",
    "reflection_samples": "/rtx/reflections/sampledLighting/samplesPerPixel",
}


def validate_subframes(value):
    if type(value) is not int or not 1 <= value <= MAX_SUBFRAMES:
        raise ValueError(f"subframes must be an integer between 1 and {MAX_SUBFRAMES}")
    return value


def render_options(overrides=None, quality="offline", subframes=None):
    """Resolve quality without importing Isaac; safe before SimulationApp starts."""
    if quality not in ("offline", "interactive"):
        raise ValueError("quality must be offline or interactive")
    options = dict(overrides or {})
    unknown = set(options) - RENDER_OPTIONS.keys() - {"renderer", "subframes"}
    if unknown:
        raise ValueError(f"Unknown rendering options: {sorted(unknown)}")
    if options.get("renderer", "RayTracedLighting") not in ("RayTracedLighting", "RealTimePathTracing", "PathTracing"):
        raise ValueError("Unsupported renderer")
    for key, value in options.items():
        if key == "renderer":
            continue
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 < value < float("inf"):
            raise ValueError(f"{key} must be positive and finite")
        if key in ("subframes", "path_tracing_spp", "path_tracing_total_spp", "direct_samples", "reflection_samples") and type(value) is not int:
            raise ValueError(f"{key} must be an integer")
    if "subframes" in options:
        validate_subframes(options["subframes"])
    defaults = dict(subframes=CAPTURE_SUBFRAMES if quality == "offline" else LIVE_SUBFRAMES,
                    path_tracing_spp=32, path_tracing_total_spp=256,
                    direct_samples=8, reflection_samples=8)
    for key, value in defaults.items():
        options[key] = max(value, options.get(key, value)) if quality == "offline" else value
    # Isaac 6.2's RTX lighting controls support 1/2/4/8 samples. Legacy task
    # configs requested 32; accumulate render subframes for additional samples.
    for key in ("direct_samples", "reflection_samples"):
        options[key] = min(8, options[key])
    if subframes is not None:
        options["subframes"] = validate_subframes(subframes)
    options['path_tracing_total_spp'] = max(options['path_tracing_total_spp'], options['path_tracing_spp'])
    return options


def rendering_info():
    return dict(revision=CAPTURE_REVISION, quality=_ACTIVE_QUALITY, **_ACTIVE_OVERRIDES)


def reset_history():
    """Invalidate screen-space history after applying a measured replay pose.

    Default-time USD edits do not supply a continuous simulation motion
    history. In a fixed camera, temporal reconstruction otherwise reuses the
    empty background when the robot enters the image for the first time.
    More subframes alone do not reliably invalidate that history.
    """
    import carb.eventdispatcher

    carb.eventdispatcher.get_eventdispatcher().dispatch_event(
        "omni.rtx.ForceResetAccumulation"
    )


def capture_state(subframes=None, *, reset=True, pause_timeline=True):
    """Reset stale pose history, then accumulate enough samples to reduce noise.

    Keep the physical/replay state fixed throughout the render samples. These
    are render samples, not simulation steps, and do not move the cameras.
    """
    import omni.replicator.core as rep

    samples = validate_subframes(subframes) if subframes is not None else _ACTIVE_OVERRIDES.get("subframes", CAPTURE_SUBFRAMES)
    if reset:
        reset_history()
    rep.orchestrator.step(
        delta_time=0.0,
        rt_subframes=samples,
        pause_timeline=pause_timeline,
        wait_for_render=True,
    )


def configure_rendering(overrides=None, *, quality=None, subframes=None):
    global _ACTIVE_OVERRIDES, _ACTIVE_QUALITY
    if overrides is not None:
        _ACTIVE_QUALITY = quality or "offline"
        _ACTIVE_OVERRIDES = render_options(overrides, _ACTIVE_QUALITY, subframes)
    elif quality is not None or subframes is not None or not _ACTIVE_OVERRIDES:
        _ACTIVE_QUALITY = quality or _ACTIVE_QUALITY
        _ACTIVE_OVERRIDES = render_options(_ACTIVE_OVERRIDES, _ACTIVE_QUALITY, subframes)
    import carb

    settings = carb.settings.get_settings()
    values = {
        # Default ACES display transform used by the existing recordings.
        "/rtx/post/tonemap/op": 4,
        "/rtx/post/tonemap/filmIso": 600.0,
        "/rtx/post/tonemap/fNumber": 5.0,
        "/rtx/post/tonemap/cameraShutter": 50.0,
        "/rtx/post/tonemap/whitepoint": 6500.0,
        "/rtx/post/histogram/enabled": False,
        "/rtx/pathtracing/spp": 32,
        "/rtx/pathtracing/totalSpp": 256,
        "/rtx/pathtracing/optixDenoiser/enabled": True,
        "/rtx/pathtracing/optixDenoiser/blendFactor": 0.0,
        "/rtx/pathtracing/optixDenoiser/temporalMode/enabled": False,
        "/rtx/pathtracing/fireflyFilter/enabled": True,
        "/rtx/post/aa/op": 4,  # DLAA: native resolution, no DLSS upscaling.
        "/rtx/post/dlss/execMode": 2,
        # Responsive RR needs a newer driver than some lab machines provide.
        # Use the stable accumulation preset instead of driver-dependent fallback.
        "/rtx/dldenoiser/responsiveDenoising": False,
        "/rtx/post/motionblur/enabled": False,
        "/rtx-transient/dlssg/enabled": False,
        "/rtx/ecoMode/enabled": False,
        "/rtx/directLighting/sampledLighting/samplesPerPixel": 8,
        "/rtx/reflections/sampledLighting/samplesPerPixel": 8,
        "/app/asyncRendering": False,
    }
    values.update({RENDER_OPTIONS[key]: value for key, value in _ACTIVE_OVERRIDES.items() if key in RENDER_OPTIONS})
    for key, value in values.items():
        settings.set(key, value)
    # SimulationApp selects the actual renderer at startup (including CLI
    # --path-tracing); do not misreport a frozen config's old renderer name.
    actual = settings.get('/rtx/rendermode')
    if actual:
        _ACTIVE_OVERRIDES['renderer'] = 'RayTracedLighting' if actual == 'RaytracedLighting' else actual
    return {key: settings.get(key) for key in values}

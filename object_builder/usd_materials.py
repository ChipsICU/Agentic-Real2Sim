"""Isaac/USD material adapter. Import pxr only inside adapter functions."""


def compile_material(stage, path, item, record=None):
    from pxr import UsdShade, Sdf, Gf
    record=record or {}
    mat=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    rgb=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in item['color_srgb']]
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    for name in ('roughness','metallic','opacity'):
        shader.CreateInput(name,Sdf.ValueTypeNames.Float).Set(float(item[name]))
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    maps=dict(record.get('texture_files',{}))
    if record.get('texture_file'):
        maps.setdefault('base_color',record['texture_file'])
    reader=UsdShade.Shader.Define(stage,path+'/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    for channel,file in maps.items():
        tex=UsdShade.Shader.Define(stage,path+'/'+channel)
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if channel=='base_color' else 'raw')
        if channel=='base_color':
            # A connected texture replaces diffuseColor. Apply the material
            # tint at the texture node so Agent color edits remain effective.
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*rgb,1.))
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        for name,kind in [('rgb',Sdf.ValueTypeNames.Float3),('r',Sdf.ValueTypeNames.Float),('a',Sdf.ValueTypeNames.Float)]:
            tex.CreateOutput(name,kind)
        target={'base_color':'diffuseColor','roughness':'roughness','normal':'normal'}[channel]
        if channel=='normal':
            scale=float(item.get('normal_scale',1.))
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2*scale,2*scale,2.,1.))
            tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-scale,-scale,-1.,0.))
        kind=Sdf.ValueTypeNames.Float if channel=='roughness' else Sdf.ValueTypeNames.Normal3f if channel=='normal' else Sdf.ValueTypeNames.Color3f
        shader.CreateInput(target,kind).ConnectToSource(tex.ConnectableAPI(),'r' if channel=='roughness' else 'rgb')
        if channel=='base_color' and record.get('texture_alpha',False):
            shader.GetInput('opacity').ConnectToSource(tex.ConnectableAPI(),'a')
            shader.CreateInput('opacityThreshold',Sdf.ValueTypeNames.Float).Set(.5)
    if record.get('colors_srgb') and not maps:
        color=UsdShade.Shader.Define(stage,path+'/Color')
        color.CreateIdAttr('UsdPrimvarReader_float3')
        color.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        color.CreateOutput('result',Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(color.ConnectableAPI(),'result')
    if 'dielectric' in item:
        optical=item['dielectric']
        mdl=UsdShade.Shader.Define(stage,path+'/DielectricMDL')
        mdl.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        mdl.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
        mdl.SetSourceAssetSubIdentifier('OmniGlass','mdl')
        for name,value,kind in [
            ('glass_color',Gf.Vec3f(*optical['transmission_color']),Sdf.ValueTypeNames.Color3f),
            ('glass_ior',optical['ior'],Sdf.ValueTypeNames.Float),
            ('frosting_roughness',item['roughness'],Sdf.ValueTypeNames.Float),
            ('depth',optical['attenuation_distance_m'],Sdf.ValueTypeNames.Float),
            ('thin_walled',optical['thin_walled'],Sdf.ValueTypeNames.Bool)]:
            mdl.CreateInput(name,kind).Set(value)
        for channel,file in maps.items():
            target={'base_color':'glass_color_texture','roughness':'roughness_texture','normal':'normal_map_texture'}[channel]
            mdl.CreateInput(target,Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        if 'normal' in maps:
            mdl.CreateInput('normal_map_strength',Sdf.ValueTypeNames.Float).Set(float(item.get('normal_scale',1.)))
        mdl.CreateOutput('out',Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(),'out')
    return mat


def asset_dependencies(geometry):
    return sorted({file for record in geometry['meshes']
                   for file in ([record['texture_file']] if 'texture_file' in record else [])
                   +list(record.get('texture_files',{}).values())})

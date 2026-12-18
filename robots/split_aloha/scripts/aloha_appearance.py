"""Photograph/GS-informed exterior corrections, independent of arm/lift geometry.

CAD remains the dimensional authority. GS is an appearance reference, not a
survey: generated GS wheels and blurred cables are not measurement evidence.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Sdf, UsdGeom, UsdShade

# These meshes are retained in the asset as invisible source geometry.
# 89 is the rear service door absent in the scan; 160 is the old lower skirt.
HIDDEN={(90,1),(89,0),(0,160),(0,174),(0,233),(0,46),(0,0),(0,33),(16,0),*((0,j) for j in (30,39,89,97,149,180,224,260))}
REVISION='user-camera-rigs-v5'

def ident(value):
    return str(value).replace('-', 'm').replace('.', 'p')


def cad_material(row, default):
    i,j=row['instance'],row['solid']
    if i==1:
        return 'LidarSilver' if j in (0,2) else 'LidarGlass' if j==1 else default
    return default


def setup_materials(scene):
    for name,c,r,m in [
        ('ExteriorWhite',(.78,.79,.76),.36,.08),
        ('LidarSilver',(.48,.51,.52),.24,.8),
        ('LidarGlass',(.021,.028,.032),.19,.35),
        ('HubMetal',(.57,.59,.57),.4,.65),
        ('DisplayGlass',(.015,.053,.039),.24,.05),
        ('CableYellow',(.36,.30,.14),.66,0),
        ('CableRed',(.28,.022,.018),.6,0),
        ('CableBlue',(.03,.075,.17),.6,0),
        ('RearGreen',(.025,.24,.085),.3,.25),
        ('LampLens',(.74,.83,.80),.18,.1),
    ]:scene.material(name,c,r,m)
    surface=UsdShade.Shader.Get(scene.s,'/World/Materials/LampLens/Surface')
    surface.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set((2.4,2.7,2.6))


def rounded_slab(scene,path,xlim,ylim,zlim,radius,mat):
    """Horizontal sheet/enclosure with actual circular corner geometry."""
    x0,x1=xlim;y0,y1=ylim;z0,z1=zlim;r=radius
    outline=[]
    for cx,cy,start in [(x1-r,y1-r,0),(x0+r,y1-r,90),(x0+r,y0+r,180),(x1-r,y0+r,270)]:
        for a in np.linspace(start,start+90,17):
            outline.append([cx+r*np.cos(np.deg2rad(a)),cy+r*np.sin(np.deg2rad(a))])
    outline=np.array(outline);n=len(outline)
    v=np.concatenate([np.c_[outline,np.full(n,z0)],np.c_[outline,np.full(n,z1)],[[np.mean(xlim),np.mean(ylim),z0],[np.mean(xlim),np.mean(ylim),z1]]])
    f=[]
    for k in range(n):
        j=(k+1)%n
        f.extend([[k,j,n+j],[k,n+j,n+k],[2*n,j,k],[2*n+1,n+k,n+j]])
    return scene.mesh(path,v,f,mat)


def cylinder(scene,path,a,b,r,mat,n=96):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    axis=b-a;axis/=np.linalg.norm(axis)
    tangent=np.cross(axis,[1,0,0] if abs(axis[0])<.9 else [0,1,0]);tangent/=np.linalg.norm(tangent)
    other=np.cross(axis,tangent);angle=np.arange(n)*2*np.pi/n
    ring=r*(np.cos(angle)[:,None]*tangent+np.sin(angle)[:,None]*other)
    v=np.concatenate([a+ring,b+ring,[a,b]])
    normals=np.concatenate([ring/r,ring/r,[-axis,axis]])
    f=[]
    for i in range(n):
        j=(i+1)%n;f.extend([[i,j,n+j],[i,n+j,n+i],[2*n,j,i],[2*n+1,n+i,n+j]])
    return scene.mesh(path,v,f,mat,normals)


def screw(scene,path,p,axis=(1,0,0),r=.003):
    p=np.array(p);axis=np.array(axis)
    scene.tube(path,p-axis*.0004,p+axis*.001,r,'Steel')


def add_exterior(scene,base):
    p=base+'/Exterior';setup_materials(scene)
    # Short rounded lower shell and dark perimeter join, as visible in all GS views.
    rounded_slab(scene,p+'/LowerSkirt',(-.36,.36),(-.25,.25),(.263,.380),.047,'ExteriorWhite')
    rounded_slab(scene,p+'/PerimeterGasket',(-.361,.361),(-.251,.251),(.379,.386),.048,'Rubber')
    scene.box(p+'/BatteryUndertray',[0,0,.245],[.38,.33,.068],'Black',.012)
    # Front LED/light windows, divided by the centre sensor aperture.
    for s in (-1,1):
        scene.box(p+f'/LightBezel_{ident(s)}',[.361,s*.119,.329],[.004,.193,.031],'Black',.006)
        scene.box(p+f'/LightLens_{ident(s)}',[.3635,s*.119,.329],[.002,.173,.019],'LampLens',.004)
    scene.box(p+'/FrontCentreSensor',[.364,0,.329],[.003,.047,.027],'Black',.002)
    # Finish the scanned side inspection plates; retain the two existing fan grilles.
    for s in (-1,1):
        # Fill the larger CAD opening flush before fitting the smaller service door.
        scene.box(p+f'/SideFlush_{ident(s)}',[-.13,s*.2488,.474],[.34,.0006,.14],'Shell',.002)
        scene.box(p+f'/SideInspection_{ident(s)}',[-.13,s*.2515,.475],[.290,.003,.103],'ExteriorWhite',.009)
        for x in (-.259,-.001):
            for z in (.437,.513):screw(scene,p+f'/SideScrew_{ident(s)}_{ident(x)}_{ident(z)}',[x,s*.254,z],(0,s,0))
        # The scan has a dark round cover above each pair of fans.
        cylinder(scene,p+f'/RoundCover_{ident(s)}',[-.257,s*.249,.824],[-.257,s*.258,.824],.037,'Black')
    # Top cover is closed on the real machine; the original CAD shell was open.
    rounded_slab(scene,p+'/TopCover',(-.333,.110),(-.223,.223),(.911,.914),.018,'ExteriorWhite')
    # Both lift-out handles and the closed lid are visible in the GS capture.
    for side in (-1,1):
        for x in (-.258,.040):
            scene.tube(p+f'/HandleFoot_{ident(side)}_{ident(x)}',[x,side*.150,.914],[x,side*.150,.945],.004,'Steel')
        scene.tube(p+f'/HandleGrip_{ident(side)}',[-.258,side*.150,.945],[.040,side*.150,.945],.004,'Steel')
    for x in (-.310,.085):
        for y in (-.203,.203):screw(scene,p+f'/LidScrew_{ident(x)}_{ident(y)}',[x,y,.914],(0,0,1))
    # The original rear door is removed, exposing a framed service aperture.
    # Interior details are simplified from the scan; no fictitious electronics specs.
    scene.box(p+'/ServiceBack',[-.185,0,.641],[.008,.327,.351],'Black',.003)
    for s in (-1,1):scene.box(p+f'/ServiceRail_{ident(s)}',[-.322,s*.160,.625],[.016,.010,.355],'Aluminium',.001)
    for z in (.463,.548,.687,.789):
        scene.box(p+f'/ServiceShelf_{ident(z)}',[-.270,0,z],[.165,.302,.009],'Aluminium',.001)
    scene.box(p+'/ElectronicsUpper',[-.281,.025,.765],[.124,.215,.056],'Black',.004)
    scene.box(p+'/ElectronicsLower',[-.294,-.017,.609],[.104,.173,.105],'Steel',.004)
    scene.box(p+'/ServiceBlanking',[-.347,-.103,.493],[.009,.086,.054],'ExteriorWhite',.002)
    for i,(y,z) in enumerate([(-.136,.818),(.126,.817),(-.12,.546),(.11,.565)]):
        pts=np.array([[-.345,y,z],[-.326,y*.6,z-.033],[-.309,y*.9,z-.071],[-.338,y*.8,.477]])
        scene.wire(p+f'/InteriorCable_{i}',pts,.0018,['CableYellow','Chain','CableRed','CableBlue'][i])
    # Rear lower controls and the small protective charging/docking bracket.
    for i,(y,mat) in enumerate([(-.075,'CableRed'),(-.025,'RearGreen'),(.065,'Black')]):
        scene.tube(p+f'/RearConnector_{i}',[-.360,y,.323],[-.367,y,.323],.009,mat)
    for s in (-1,1):
        scene.tube(p+f'/DockSide_{ident(s)}',[-.365,s*.115,.281],[-.423,s*.115,.216],.006,'Black')
        scene.tube(p+f'/DockUpright_{ident(s)}',[-.423,s*.115,.216],[-.423,s*.115,.267],.006,'Black')
    for z in (.216,.267):scene.tube(p+f'/DockCross_{ident(z)}',[-.423,-.115,z],[-.423,.115,z],.006,'Black')
    scene.box(p+'/DockContact',[-.412,0,.239],[.005,.192,.032],'HubMetal',.001)
    # Wheels use their original CAD meshes/materials without added hub overlays.

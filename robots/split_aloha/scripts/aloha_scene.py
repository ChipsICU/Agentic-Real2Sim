"""Studio presentation around the reusable robot asset."""
from paths import ASSETS
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
from piper.geometry import Scene
from aloha_model import HERE

VIEWS={
 'ThreeQuarter':((2.9,-3.4,2.35),(.10,0,.85),53),
 'Front':((3.7,0,2.1),(.10,0,.84),57),
 'Rear':((-2.6,2.8,2.1),(.05,0,.87),52),
 'Side':((0,-3.9,2.2),(.05,0,.86),56),
 'LiftDetail':((1.65,-1.85,1.95),(.22,0,1.15),57),
 'ColumnLabel':((.85,-.42,1.420),(.223,0,1.420),55),
 'TopLabel':((.08,-.13,1.99),(.176,0,1.5575),62),
 'RearDetail':((-1.5,1.45,1.18),(-.15,0,.57),62),
 'BaseDetail':((1.65,-1.6,1.25),(.05,0,.43),60),
}

def aim(scene,prim,eye,target):
 eye=np.array(eye,dtype=float);forward=np.array(target)-eye;forward/=np.linalg.norm(forward)
 right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
 scene.transform(prim,eye,Rotation.from_matrix(np.stack([right,up,-forward],axis=1)))

def build_preview(physics=False):
 path=ASSETS/('SplitAlohaSim.usda' if physics else 'SplitAlohaPreview.usda')
 stage=Usd.Stage.CreateNew(str(path));world=UsdGeom.Xform.Define(stage,'/World');world.GetPrim().GetReferences().AddReference('./SplitAlohaPhysics.usdc' if physics else './SplitAloha.usdc')
 stage.SetDefaultPrim(world.GetPrim());UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z')
 scene=Scene(stage);scene.material('Floor',(.19,.21,.23),.8,0)
 floor=scene.box('/World/Studio/Floor',[0,0,-.017],[200,200,.03],'Floor',.001)
 if physics:UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
 dome=UsdLux.DomeLight.Define(stage,'/World/Studio/Ambient');dome.CreateIntensityAttr(400);dome.CreateColorAttr((.88,.93,1))
 for name,eye,target,power,color,w,h in [
  ('Key',(1.2,-1.8,3.4),(0,0,.9),1700,(1,.96,.90),2,2),
  ('Fill',(-1.2,2,2.5),(0,0,1),1000,(.88,.94,1),1.8,2.2),
  ('Rim',(-1.6,-.5,2.9),(0,0,1),1400,(1,1,1),1,2.4)]:
  light=UsdLux.RectLight.Define(stage,'/World/Studio/'+name);light.CreateIntensityAttr(power);light.CreateColorAttr(color);light.CreateWidthAttr(w);light.CreateHeightAttr(h);aim(scene,light,eye,target)
 for name,(eye,target,focal) in VIEWS.items():
  c=UsdGeom.Camera.Define(stage,'/World/Cameras/'+name);c.CreateHorizontalApertureAttr(36);c.CreateVerticalApertureAttr(27);c.CreateFocalLengthAttr(focal);c.CreateClippingRangeAttr((.01,100));aim(scene,c,eye,target)
 stage.GetRootLayer().customLayerData={'cameraSettings':{'boundCamera':'/World/Cameras/ThreeQuarter'}}
 stage.SetTimeCodesPerSecond(60);stage.SetFramesPerSecond(60);stage.SetStartTimeCode(0);stage.SetEndTimeCode(480);stage.GetRootLayer().Save()
 return stage

"""Bounded diagnostic operations. Camera fitting uses optional photo dependencies."""
from .io_utils import read, digest, inside


def fit_camera(source_path, arguments, output):
    import cv2
    import numpy as np
    from scipy.optimize import least_squares
    from PIL import Image, ImageOps, ImageDraw
    im=ImageOps.exif_transpose(Image.open(source_path)).convert('RGB')
    w,h=im.size
    obj=np.array([x['point_m'] for x in arguments['landmarks']],dtype=float)
    pixels=np.array([x['uv'] for x in arguments['landmarks']],dtype=float)*[w-1,h-1]
    focal=max(w,h)*1.2
    K=np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1.]])
    ok,r,t=cv2.solvePnP(obj,pixels,K,None,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:raise ValueError('camera pose fit failed')
    def residual(x):
        k=K.copy();k[0,0]=k[1,1]=np.exp(x[6])
        points,_=cv2.projectPoints(obj,x[:3],x[3:6],k,None)
        return (points[:,0]-pixels).ravel()
    initial=np.r_[r.ravel(),t.ravel(),np.log(focal)]
    fit=least_squares(residual,initial,bounds=(np.r_[[-np.inf]*6,np.log(.3*max(w,h))],np.r_[[np.inf]*6,np.log(8*max(w,h))]),max_nfev=500)
    errors=residual(fit.x).reshape(-1,2);rms=float(np.sqrt(np.mean(np.sum(errors**2,axis=1))))
    rotation,_=cv2.Rodrigues(fit.x[:3]);eye=-rotation.T@fit.x[3:6]
    if np.any((obj@rotation.T+fit.x[3:6])[:,2]<=0):raise ValueError('camera fit puts landmarks behind camera')
    predicted=pixels+errors;draw=ImageDraw.Draw(im)
    for p,q in zip(pixels,predicted):
        draw.ellipse([p[0]-5,p[1]-5,p[0]+5,p[1]+5],outline='lime',width=2)
        draw.line([tuple(p),tuple(q)],fill='red',width=3)
    im.thumbnail((1200,1200));im.save(output/'fit-overlay.png')
    return {'camera':{'eye_m':eye.tolist(),'target_m':(eye+rotation.T[:,2]).tolist(),
                      'up':(-rotation.T[:,1]).tolist(),'horizontal_aperture_mm':36.,
                      'focal_length_mm':float(np.exp(fit.x[6])*36/w),'rms_px':rms,'source_size_px':[w,h]},
            'source_size_px':[w,h], 'landmarks':arguments['landmarks'],
            'quality':'APPROXIMATE_FIT' if rms<=arguments['max_rms_px'] else 'FIT_REJECTED',
            'scope':'Landmark reprojection with centered square pixels; no exact camera calibration or shape validation.'}


def inspect_mesh(run, request, arguments):
    from .geometry_tools import audit_mesh
    revision=request['context'].get('current')
    if not revision:raise ValueError('mesh inspection needs a built candidate')
    geometry=read(run/'revisions'/revision/'geometry.json')
    selected=[r for r in geometry['meshes'] if r['id'] in arguments['shape_ids'] or r['source_shape'] in arguments['shape_ids']]
    if not selected:raise ValueError('no matching mesh')
    return {'meshes':[dict(audit_mesh(r)[0],material=r['material'],collision=r['collision'],
                           normals_policy=r.get('normals_policy'),bounds_m=[[min(v[i] for v in r['vertices_m']) for i in range(3)],
                           [max(v[i] for v in r['vertices_m']) for i in range(3)]]) for r in selected],
            'scope':'Static candidate inspection, not rendered visibility or contact acceptance.'}

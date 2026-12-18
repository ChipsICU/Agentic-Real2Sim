"""Optional photo operations. No model SDK or simulator imports.

Coordinates are EXIF-oriented image fractions, x right / y down. Panel UV is
x right / y up. Originals are never changed. Every edit has its own record.
"""
import math
from pathlib import Path

from .io_utils import digest, inside, write


def textures(spec, source, output, run):
    """Content-addressed cache includes inputs, edits and compiler implementation."""
    import hashlib, json, shutil
    from .io_utils import read, manifest, verify
    if not spec.get('textures'):
        return {}
    if run is None:
        return _textures_uncached(spec,source,output,run)
    hashes={i['id']:digest(inside(run,i['path'])) for i in source['images']}
    key=hashlib.sha256(json.dumps({'textures':spec['textures'],'sources':hashes,
                                  'compiler':digest(Path(__file__))},sort_keys=True).encode()).hexdigest()
    cache=Path(run)/'cache'/'textures'/key
    if cache.is_dir():
        verify(cache)
        shutil.copytree(cache/'textures',output/'textures',dirs_exist_ok=True)
        shutil.copyfile(cache/'texture-report.json',output/'texture-report.json')
        return read(output/'texture-report.json')['textures']
    result=_textures_uncached(spec,source,output,run)
    cache.mkdir(parents=True)
    shutil.copytree(output/'textures',cache/'textures')
    shutil.copyfile(output/'texture-report.json',cache/'texture-report.json');manifest(cache)
    return result


def _textures_uncached(spec, source, output, run):
    if not spec.get('textures'):
        return {}
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    images={i['id']:i for i in source['images']}
    result={};root=output/'textures';root.mkdir(exist_ok=True)
    for item in spec['textures']:
        path=inside(run,images[item['image']]['path'])
        image=np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))
        h,w=image.shape[:2];tw,th=item['size_px']
        corners=np.asarray(item['corners_uv'],np.float32)*[w-1,h-1]
        matrix=cv2.getPerspectiveTransform(corners.astype('float32'),np.float32([[0,0],[tw-1,0],[tw-1,th-1],[0,th-1]]))
        pixels=cv2.warpPerspective(image,matrix,(tw,th),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        before=pixels.copy();mask=np.zeros((th,tw),np.uint8)
        inpaint_mask=np.zeros_like(mask)
        regions=[]
        for region in item['fill_regions']:
            x0,y0=np.floor(np.array(region['min_uv'])*[tw,th]).astype(int)
            x1,y1=np.ceil(np.array(region['max_uv'])*[tw,th]).astype(int)
            if region.get('method') == 'local_surface':
                # Occluders touching a photographed panel edge have no clean
                # exterior boundary. Include the adjacent strip rather than
                # preserving table pixels as a Poisson boundary condition.
                dx=(x1-x0)*.3;dy=(y1-y0)*.3
                if x0<dx:x0=0
                if tw-x1<dx:x1=tw
                if y0<dy:y0=0
                if th-y1<dy:y1=th
            regions.append((region,x0,y0,x1,y1))
            mask[max(0,y0):min(th,y1),max(0,x0):min(tw,x1)]=255
            if region.get('method') != 'local_surface':
                inpaint_mask[max(0,y0):min(th,y1),max(0,x0):min(tw,x1)]=255
        if inpaint_mask.any():
            # Nearest observed pixels remove feet/background without introducing a new asset.
            # Inpainting is explicitly synthetic completion, not observed surface evidence.
            pixels=cv2.inpaint(pixels,inpaint_mask,7,cv2.INPAINT_TELEA)
        for region,x0,y0,x1,y1 in regions:
            if region.get('method') != 'local_surface':
                continue
            # Match the surrounding neutral surface rather than propagating
            # the silhouette of a removed foot into Telea's fill. Fit smooth
            # illumination to a clean surrounding band; preserve all pixels
            # outside the declared rectangle.
            margin=max(3,round(min(x1-x0,y1-y0)*.25))
            bx0=max(0,x0-margin);bx1=min(tw,x1+margin)
            by0=max(0,y0-margin);by1=min(th,y1+margin)
            yy,xx=np.mgrid[by0:by1,bx0:bx1]
            valid=mask[by0:by1,bx0:bx1]==0
            if valid.sum()<12:raise ValueError('local_surface fill needs an observed surrounding band')
            x=(xx-(x0+x1)/2)/max(x1-x0,1);y=(yy-(y0+y1)/2)/max(y1-y0,1)
            basis=np.stack([np.ones_like(x),x,y],axis=-1)
            a=basis[valid];b=before[by0:by1,bx0:bx1][valid].astype(float)
            # Robust least squares excludes dark residual edges and highlights.
            keep=np.ones(len(b),dtype=bool)
            for _ in range(3):
                coef=np.linalg.lstsq(a[keep],b[keep],rcond=None)[0]
                residual=np.linalg.norm(b-a@coef,axis=1)
                keep=residual<=np.quantile(residual,.8)
            fitted=basis@coef
            # Reintroduce a small amount of observed fine grain, without
            # manufacturing new scratches or copying another object's marks.
            noise=(b-a@coef)[keep]
            rng=np.random.default_rng(0)
            grain=noise[rng.integers(0,len(noise),size=(y1-y0,x1-x0))]
            grain=np.clip(grain,-2,2)
            target=fitted[y0-by0:y1-by0,x0-bx0:x1-bx0]+grain
            if x0==0 or y0==0 or x1==tw or y1==th:
                fy,fx=np.mgrid[0:y1-y0,0:x1-x0]
                distances=[]
                if x0>0:distances.append(fx)
                if x1<tw:distances.append(x1-x0-1-fx)
                if y0>0:distances.append(fy)
                if y1<th:distances.append(y1-y0-1-fy)
                if not distances:raise ValueError('local_surface cannot replace the entire source texture')
                blend=np.clip(np.minimum.reduce(distances)/(max(3,min(x1-x0,y1-y0)*.18)),0,1)
                blend=(blend*blend*(3-2*blend))[:,:,None]
                pixels[y0:y1,x0:x1]=np.clip(target*blend+before[y0:y1,x0:x1]*(1-blend),0,255).astype('uint8')
                continue
            # Poisson blending enforces the observed boundary values instead
            # of leaving an alpha-blended rectangular illumination patch.
            # Padding also supports footprints that touch the image boundary.
            patch=np.clip(target,0,255).astype('uint8')
            if min(patch.shape[:2]) < 4:
                raise ValueError('local_surface region must span at least four pixels')
            padding=max(patch.shape[:2])+4
            padded=cv2.copyMakeBorder(pixels,padding,padding,padding,padding,cv2.BORDER_REFLECT_101)
            clone_mask=np.full(patch.shape[:2],255,np.uint8)
            center=(padding+x0+patch.shape[1]//2,padding+y0+patch.shape[0]//2)
            padded=cv2.seamlessClone(patch,padded,clone_mask,center,cv2.NORMAL_CLONE)
            pixels=padded[padding:padding+th,padding:padding+tw].copy()
        n=item['edge_fill_px']
        if n:
            if 2*n>=min(tw,th):raise ValueError('edge fill consumes entire texture')
            pixels[:n]=pixels[n:n+1];pixels[-n:]=pixels[-n-1:-n]
            pixels[:,:n]=pixels[:,n:n+1];pixels[:,-n:]=pixels[:,-n-1:-n]
        green_count=0
        if item['neutralize_green']:
            color=pixels.astype(np.float32)
            # Smoothly desaturate green/yellow-green spill on a declared neutral
            # surface. Protect blue marks and strongly red/orange controls.
            weight=(np.clip((color[:,:,1]-np.minimum(color[:,:,0],color[:,:,2]))/12,0,1)
                    *np.clip((color[:,:,1]-.72*color[:,:,0])/12,0,1)
                    *np.clip((1.35*color[:,:,1]-color[:,:,2])/12,0,1))
            weight=weight*weight*(3-2*weight)
            lum=color@np.array([.2126,.7152,.0722],np.float32)
            color=color*(1-weight[:,:,None])+lum[:,:,None]*weight[:,:,None]
            green_count=int((weight>0).sum())
            pixels=np.rint(color).clip(0,255).astype('uint8')
        name='textures/'+item['id']+'.png';Image.fromarray(pixels).save(output/name)
        Image.fromarray(mask).save(root/(item['id']+'-fill-mask.png'))
        Image.fromarray((np.any(before!=pixels,axis=2)*255).astype('uint8')).save(root/(item['id']+'-edit-mask.png'))
        record={'source_image':item['image'],'source_sha256':digest(path),'oriented_size_px':[w,h],
                'corners_uv':item['corners_uv'],'homography':matrix.tolist(),'texture_file':name,
                'texture_sha256':digest(output/name),'size_px':[tw,th], 'fill_regions':item['fill_regions'],
                'filled_pixels':int((mask>0).sum()),'edge_fill_px':n,'green_pixels_neutralized':green_count,
                'effective_fill_regions_px':[{'min':[int(x0),int(y0)],'max':[int(x1),int(y1)]} for _,x0,y0,x1,y1 in regions],
                'changed_pixels':int(np.any(before!=pixels,axis=2).sum()),'reason':item['reason'],
                'color_correction':'smooth green/yellow-green desaturation, preserving luminance; blue and strong red protected' if item['neutralize_green'] else 'none',
                'surface_fill':'robust surrounding-plane fit, fine grain, Poisson boundary blending',
                'scope':'derived photo appearance; lighting may remain baked; filled pixels are assumptions'}
        write(root/(item['id']+'.json'),record);result[item['id']]=record
    write(output/'texture-report.json',{'textures':result})
    return result


def in_region(u,v,region):
    x=(u-region['center_uv'][0])/(region['size_uv'][0]/2)
    y=(v-region['center_uv'][1])/(region['size_uv'][1]/2)
    return x*x+y*y<=1 if region['kind']=='ellipse' else abs(x)<=1 and abs(y)<=1


def panel(shape, texture_path=None):
    """Generate UV-mapped flat panels with sampled rounded edges/holes.

    Size X/Y is local face width/height. Z is reserved as positive bookkeeping
    thickness; vertices lie on z=0. Resolution bounds geometry cost explicitly.
    """
    w,h,_=shape['size_m'];spec=shape['panel'];nx,ny=spec['resolution'];r=spec['corner_radius_m']
    pixels=None
    if 'perforation' in spec:
        import numpy as np
        from PIL import Image
        pixels=np.asarray(Image.open(texture_path).convert('RGB'))
    points=[];faces=[];uv=[];indices={}
    def vertex(x,y):
        key=(x,y)
        if key not in indices:
            indices[key]=len(points);u=x/nx;v=y/ny
            points.append([(u-.5)*w,(v-.5)*h,0]);uv.append([u,v])
        return indices[key]
    for iy in range(ny):
        for ix in range(nx):
            u=(ix+.5)/nx;v=(iy+.5)/ny;x=(u-.5)*w;y=(v-.5)*h
            qx=max(abs(x)-(w/2-r),0);qy=max(abs(y)-(h/2-r),0)
            if qx*qx+qy*qy>r*r:continue
            if any(in_region(u,v,reg) for reg in spec['holes']):continue
            perf=spec.get('perforation')
            if perf and in_region(u,v,perf['region']):
                py=min(int((1-v)*pixels.shape[0]),pixels.shape[0]-1);px=min(int(u*pixels.shape[1]),pixels.shape[1]-1)
                if float(pixels[py,px].mean())<perf['dark_threshold']:continue
            a,b,c,d=vertex(ix,iy),vertex(ix+1,iy),vertex(ix+1,iy+1),vertex(ix,iy+1)
            faces.extend([[a,b,c],[a,c,d]])
    if not faces:raise ValueError('panel contains no visible cells')
    return points,faces,uv


def annulus(shape):
    n=64;ro=shape['radius_m'];ri=shape['inner_radius_m'];h=shape['height_m']
    points=[[r*math.cos(i*2*math.pi/n),r*math.sin(i*2*math.pi/n),z]
            for r,z in [(ro,-h/2),(ro,h/2),(ri,h/2),(ri,-h/2)] for i in range(n)]
    faces=[]
    for ring in range(4):
        other=(ring+1)%4
        for i in range(n):
            j=(i+1)%n;a=ring*n+i;b=ring*n+j;c=other*n+j;d=other*n+i
            faces.extend([[a,b,c],[a,c,d]])
    return points,faces


def prepare_input(images, description, output, dimensions=None, dimension_order=None, remove_green_spill=False):
    """Freeze a folder inventory as neutral image IDs, without semantic labels."""
    import os
    from .contracts import validate_input
    root=Path(images).resolve();output=Path(output).resolve()
    paths=sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'})
    if not 1<=len(paths)<=16:raise ValueError('photo input requires 1..16 images')
    value={'schema_version':'1.0','workflow':'photo','description':description,
           'images':[{'id':f'photo_{i+1:02d}','path':os.path.relpath(p,output.parent),
                      'description':'Unclassified source photo; determine faces and orientation jointly from all images.'} for i,p in enumerate(paths)],
           'properties':[{'id':name,'value':None,'unit':unit,'origin':'unknown','evidence':['input:description']}
                         for name,unit in [('mass','kg'),('friction','dimensionless')]],
           'task':'Produce a portable visual asset faithful to every visible side. No physical behavior requested.',
           'appearance':{'remove_green_spill':remove_green_spill},
           'requirements':[{'id':'all_views','kind':'visual','required':True,'description':'Match all observed faces and attachment locations in the intended object frame, even when photographs show different resting orientations. Inspect all source photos.'},
                           {'id':'photo_appearance','kind':'visual','required':True,'description':'Preserve visible labels, grilles, ports and surface finish using rectified photo textures and appropriate geometry. Remove background contamination; never leave a tabletop border on the object.'},
                           {'id':'dimensions','kind':'dimensional' if dimensions is not None else 'visual','required':True,'description':'Match the supplied named dimensions within the declared tolerance, including protrusions according to scope.'}]}
    if dimensions is not None:
        if dimension_order is None or sorted(dimension_order)!=['depth','height','width']:raise ValueError('dimensions need explicit width/height/depth order')
        if len(dimensions)!=3:raise ValueError('exactly three dimensions are required')
        named=dict(zip(dimension_order,dimensions))
        xyz=[named[k]/1000 for k in ['width','depth','height']]
        value['dimensions']={'xyz_m':xyz,'tolerance_m':.0005,'scope':'overall','source':'operator supplied millimetres with explicit axis names'}
        value['properties'] += [{'id':name,'value':v,'unit':'m','origin':'user_measurement','evidence':['input:description']} for name,v in zip(['width','depth','height'],xyz)]
    validate_input(value);output.parent.mkdir(parents=True,exist_ok=True);write(output,value)
    return {'input':str(output),'images':len(paths),'status':'PREPARED','next':'init --input this file --runtime local runtime; then auto'}

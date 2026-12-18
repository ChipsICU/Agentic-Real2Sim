"""Portable surface editing helpers used by the separate USD assembly worker."""


def cut_rectangle(vertices, triangles, uv, axes, low, high):
    """Subtract a rectangular opening from triangle surfaces, interpolating UVs.

    Successive half-plane partitions preserve all of each original triangle
    outside the cut; there is no coplanar patch covering an uncut panel.
    """
    result=[];faces=[];tex=[]
    def split(poly,axis,bound,sign):
        inside=[];outside=[]
        for a,b in zip(poly,poly[1:]+poly[:1]):
            da=sign*(a[axis]-bound);db=sign*(b[axis]-bound)
            (inside if da>=0 else outside).append(a)
            if (da<0)!=(db<0):
                t=da/(da-db);point=[x+t*(y-x) for x,y in zip(a,b)]
                inside.append(point);outside.append(point)
        return inside,outside
    def emit(poly):
        if len(poly)<3:return
        for j in range(1,len(poly)-1):
            tri=[poly[0],poly[j],poly[j+1]]
            a,b,c=tri;x=[b[i]-a[i] for i in range(3)];y=[c[i]-a[i] for i in range(3)]
            area=[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]
            if sum(v*v for v in area)<1e-24:continue
            n=len(result);faces.append([n,n+1,n+2]);result.extend(p[:3] for p in tri)
            if uv:tex.extend(p[3:] for p in tri)
    for face in triangles:
        remainder=[list(vertices[i])+(list(uv[i]) if uv else []) for i in face]
        for axis,bound,sign in [(axes[0],low[0],1),(axes[0],high[0],-1),
                                (axes[1],low[1],1),(axes[1],high[1],-1)]:
            if not remainder:break
            remainder,outside=split(remainder,axis,bound,sign);emit(outside)
    return result,faces,tex


def detect_dark_socket(image, region=(.64,.83, .98,.98)):
    """Find the dark connector housing within a declared image search region.

    The region is a coarse image observation, not a manually marked corner set.
    Returns a measured image bounding rectangle, never a metric dimension.
    """
    import cv2
    import numpy as np
    from PIL import Image
    im=np.asarray(Image.open(image).convert('RGB'));h,w=im.shape[:2]
    x0,y0,x1,y1=[round(v*s) for v,s in zip(region,(w,h,w,h))]
    crop=im[y0:y1,x0:x1];gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    mask=np.uint8(gray<48)*255
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for x,y,width,height,area in stats[1:]:
        if width>10 and height>10 and 1.1<width/height<2.5:
            candidates.append((int(area),int(x),int(y),int(width),int(height)))
    if not candidates:raise ValueError('no dark socket rectangle in declared search region')
    _,x,y,width,height=max(candidates)
    return {'bounds_uv':[(x+x0)/w,(y+y0)/h,(x+x0+width)/w,(y+y0+height)/h],
            'center_uv':[(x+x0+width/2)/w,(y+y0+height/2)/h],
            'method':'dark connected component in coarse observed inlet region',
            'source_size_px':[w,h]}

"""Reusable solid geometry and audits; no simulator or model dependencies."""
import math
from collections import Counter


def rounded_outline(width, depth, radius, steps=8):
    radius = min(radius, width/2, depth/2)
    if radius <= 0:
        return [[-width/2,-depth/2], [width/2,-depth/2], [width/2,depth/2], [-width/2,depth/2]]
    points = []
    for x,y,start in [(width/2-radius,depth/2-radius,0),
                      (-width/2+radius,depth/2-radius,90),
                      (-width/2+radius,-depth/2+radius,180),
                      (width/2-radius,-depth/2+radius,270)]:
        for i in range(steps+1):
            a = math.radians(start+i*90/steps)
            points.append([x+radius*math.cos(a), y+radius*math.sin(a)])
    return points


def solid_polygon(polygon, height):
    """Extrude a convex CCW polygon along local Z, with outward winding."""
    n = len(polygon)
    vertices = [[x,y,z] for z in (-height/2,height/2) for x,y in polygon]
    faces = []
    for i in range(n):
        j = (i+1)%n
        faces.extend([[i,j,n+j],[i,n+j,n+i]])
    for i in range(1,n-1):
        faces.extend([[0,i+1,i],[n,n+i,n+i+1]])
    return vertices,faces


def tray(size, wall, radius):
    """One manifold open-top tray: outer bottom/walls, rim, inner walls/floor."""
    w,d,h = size
    if 2*wall >= min(w,d) or wall >= h:
        raise ValueError("tray wall consumes interior")
    outer = rounded_outline(w,d,radius)
    inner = rounded_outline(w-2*wall,d-2*wall,max(radius-wall,1e-7))
    # Use the same rounded sampling count on both loops, including square corners.
    if len(outer)!=len(inner):
        outer = rounded_outline(w,d,max(radius,1e-7))
    n = len(outer)
    vertices = ([[x,y,-h/2] for x,y in outer] + [[x,y,h/2] for x,y in outer]
                + [[x,y,h/2] for x,y in inner] + [[x,y,-h/2+wall] for x,y in inner])
    faces = []
    for i in range(n):
        j=(i+1)%n
        for a,b,c,e in [(i,j,n+j,n+i),(n+i,n+j,2*n+j,2*n+i),
                        (2*n+i,2*n+j,3*n+j,3*n+i)]:
            faces.extend([[a,b,c],[a,c,e]])
    for i in range(1,n-1):
        faces.extend([[0,i+1,i],[3*n,3*n+i,3*n+i+1]])
    return vertices,faces


def sample_route(controls, subdivisions=16):
    """Centripetal cubic Hermite interpolation with exact control knots.

    Mathematical approach follows the PiPER cable routing reference, implemented
    locally with stdlib only. No runtime import from that workspace.
    """
    intervals=[math.sqrt(math.dist(a,b)) for a,b in zip(controls,controls[1:])]
    if any(t<1e-8 for t in intervals):
        raise ValueError("duplicate cable control point")
    secants=[[(b[j]-a[j])/t for j in range(3)] for a,b,t in zip(controls,controls[1:],intervals)]
    tangents=[secants[0]]
    for i in range(1,len(controls)-1):
        tangents.append([(secants[i-1][j]*intervals[i]+secants[i][j]*intervals[i-1])/
                         (intervals[i-1]+intervals[i]) for j in range(3)])
    tangents.append(secants[-1])
    result=[]
    for i,t in enumerate(intervals):
        for k in range(subdivisions):
            u=k/subdivisions
            result.append([(2*u**3-3*u*u+1)*controls[i][j]+(u**3-2*u*u+u)*t*tangents[i][j]
                           +(-2*u**3+3*u*u)*controls[i+1][j]+(u**3-u*u)*t*tangents[i+1][j] for j in range(3)])
    return result+[list(controls[-1])]


def audit_mesh(record):
    vertices, faces = record['vertices_m'], record['triangles']
    edges=Counter(); directed=Counter(); volume=0.; normals=[[0.,0.,0.] for _ in vertices]
    for face in faces:
        a,b,c=[vertices[i] for i in face]
        u=[b[i]-a[i] for i in range(3)];v=[c[i]-a[i] for i in range(3)]
        normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        volume+=sum(a[i]*normal[i] for i in range(3))/6
        for idx in face:
            normals[idx]=[normals[idx][i]+normal[i] for i in range(3)]
        for i,j in zip(face,face[1:]+face[:1]):
            edges[tuple(sorted((i,j)))]+=1;directed[i,j]+=1
    for i,v in enumerate(normals):
        length=math.sqrt(sum(x*x for x in v))
        normals[i]=[x/length for x in v] if length>1e-15 else [0.,0.,1.]
    return dict(id=record['id'], role=record.get('role','both'),
                boundary_edges=sum(v==1 for v in edges.values()),
                nonmanifold_edges=sum(v>2 for v in edges.values()),
                winding_conflicts=sum(v>1 for v in directed.values()),
                signed_volume_m3=volume), normals

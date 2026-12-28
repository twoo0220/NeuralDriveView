"""Vehicle mesh, ray casting and depth-aware composition."""
import cv2 as cv
import numpy as np
import open3d as o3d

from neuraldrive.geometry import viewpoint


PAINT = (207, 221, 230)


GLASS = (39, 60, 81)


DARK = (25, 30, 38)


LED = (255, 37, 36)


def car_mesh():
    vertices, faces, colors = [], [], []

    def face(points, color):
        start = len(vertices)
        vertices.extend(points)
        for j in range(1, len(points)-1):
            faces.append((start, start+j, start+j+1))
            colors.append(color)

    def link(a, b, color):
        for i in range(len(a)):
            face([a[i-1], a[i], b[i], b[i-1]], color)

    def box(center, dims, color):
        x, y, z = np.array(dims)/2
        lower = np.array([[-x,-y,-z], [x,-y,-z], [x,y,-z], [-x,y,-z]]) + center
        upper = lower + [0,0,2*z]
        face(lower, color)
        link(lower, upper, color)
        face(upper, color)

    def ring(z, rear, front, half, power=6):
        a = np.arange(64)*np.pi/32
        def curve(t):
            return np.sign(t)*np.abs(t)**(2/power)
        return np.column_stack(((front+rear)/2+(front-rear)/2*curve(np.cos(a)),
                                half*curve(np.sin(a)),np.full(64,z)))

    # Body profile, with a tapered glasshouse and panoramic roof.
    profile = [
        (.18,-.83,3.50,.82,DARK), (.29,-.98,3.66,.88,DARK),
        (.39,-1.01,3.69,.89,PAINT), (.57,-.94,3.68,.905,PAINT),
        (.73,-.97,3.66,.915,PAINT), (.86,-.96,3.49,.91,PAINT),
        (.94,-.88,3.02,.885,PAINT), (.99,-.77,2.55,.865,PAINT),
        (1.02,-.69,2.48,.85,DARK), (1.38,-.10,1.90,.73,GLASS),
        (1.46,.08,1.74,.695,GLASS), (1.49,.11,1.71,.675,PAINT),
        (1.51,.17,1.65,.59,PAINT), (1.52,.25,1.56,.54,GLASS)]
    last = None
    for z, rear, front, half, color in profile:
        row = ring(z,rear,front,half)
        if last is not None:
            link(last,row,color)
        else:
            face(row,color)
        last = row
    face(last,GLASS)
    box((.87,0,1.521),(.065,1.12,.012),DARK)
    box((-.115,0,1.427),(.14,1.27,.036),PAINT)
    box((-.19,0,1.413),(.018,.62,.018),LED)
    # Recessed rear panel, running lights, plate and bumper.
    box((-.962,0,.787),(.036,1.47,.14),DARK)
    box((-.984,0,.824),(.012,1.45,.022),LED)
    box((-.974,0,.568),(.048,.54,.154),DARK)
    box((-1.001,0,.568),(.015,.45,.103),(182,194,204))
    box((-1.004,0,.323),(.04,1.42,.086),DARK)
    for s in (-1,1):
        box((-.985,.599*s,.776),(.021,.275,.053),LED)
        box((-1.016,.615*s,.409),(.032,.22,.025),(183,20,22))
        box((3.651,.55*s,.689),(.046,.34,.045),(245,250,255))
        box((2.08,.945*s,1.027),(.19,.235,.105),DARK)
        face([[.84,.851*s,1.02],[.94,.851*s,1.02],
              [.94,.731*s,1.38],[.84,.731*s,1.38]],DARK)
        for x in (0.,2.76):
            a = np.arange(32)*np.pi/16
            def wheel(r, y):
                return np.column_stack((x+r*np.cos(a),np.full(32,y*s),.345+r*np.sin(a)))
            link(wheel(.345,.69),wheel(.345,.946),DARK)
            face(wheel(.345,.946),DARK)
            face(wheel(.248,.949),(119,134,144))
            face(wheel(.216,.951),(39,45,55))
            for t in np.arange(7)*2*np.pi/7:
                face([[x+r*np.cos(t+d),s*.953,.345+r*np.sin(t+d)]
                      for r,d in ((.038,-.38),(.224,-.08),(.224,.08),(.038,.38))],PAINT)
            face(wheel(.06,.955),DARK)
    return np.array(vertices,np.float32), np.array(faces,np.uint32), np.array(colors,np.float32)


def render_car(eye, target):
    basis, k = viewpoint(eye,target)
    vertices, faces, colors = car_mesh()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices),o3d.core.Tensor(faces))
    # Twice the resolution in each axis. Unnormalized rays make t_hit optical Z.
    y,x = np.mgrid[:1080,:1920].astype(np.float32)
    u = ((x+.5)/2-.5-k[0,2])/k[0,0]
    v = ((y+.5)/2-.5-k[1,2])/k[1,1]
    rays = np.empty((1080,1920,6),np.float32)
    rays[:,:,:3] = eye
    rays[:,:,3:] = np.stack([u,v,np.ones_like(v)],axis=-1) @ basis.astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    z = hit['t_hit'].numpy().copy()
    valid = np.isfinite(z)
    if not valid.any():
        raise ValueError("Vehicle outside camera view")
    ids = hit['primitive_ids'].numpy()[valid]
    normals = hit['primitive_normals'].numpy()[valid]
    normals[np.sum(normals*rays[:,:,3:][valid],axis=1)>0] *= -1
    light = np.array([-.42,.55,.72])
    diffuse = .56 + .26*normals[:,2] + .29*np.maximum(0,normals@light)
    rgb = colors[ids]
    shaded = rgb*diffuse[:,None]
    shaded[rgb[:,0]==255] = rgb[rgb[:,0]==255]
    paint = np.zeros((1080,1920,3),np.uint8)
    paint[valid] = np.clip(shaded[:,::-1],0,255)
    # Soft contact shadow on the z=0 plane, restricted to near-ground observations.
    direction = rays[::2,::2,3:]
    plane = np.full(direction.shape[:2],np.inf)
    np.divide(-eye[2],direction[:,:,2],out=plane,where=direction[:,:,2]<-1e-5)
    xy = eye[:2]+direction[:,:,:2]*np.minimum(plane,100)[:,:,None]
    distance = ((xy[:,:,0]-1.34)/2.48)**8+(xy[:,:,1]/1.04)**8
    shadow = .60*np.exp(-.65*distance)
    return paint,z,shadow,plane


def composite(base, depth, car):
    paint,z,shadow,plane = car
    bg = base.copy()
    ground = (depth>0) & (np.abs(depth-plane)<.55)
    bg[ground] = base[ground]*(1-shadow[ground,None])
    d = np.repeat(np.repeat(depth,2,axis=0),2,axis=1)
    visible = np.isfinite(z) & ((d==0) | (z<d))
    canvas = np.repeat(np.repeat(bg,2,axis=0),2,axis=1)
    canvas[visible] = paint[visible]
    return cv.resize(canvas,(960,540),interpolation=cv.INTER_AREA), visible

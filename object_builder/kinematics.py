"""Named-link forward kinematics and curve attachment; simulator independent."""
def link_transforms(spec, positions):
    import numpy as np
    from scipy.spatial.transform import Rotation
    links={l['id']:l for l in spec['links']};result={}
    children={j['child']:j for j in spec['joints']}
    def solve(name):
        if name in result:return result[name]
        matrix=np.eye(4);matrix[:3,3]=links[name]['origin_m']
        if name in children:
            joint=children[name];parent=joint['parent'];axis=np.eye(3)['XYZ'.index(joint['axis'])]
            motion=np.eye(4);q=positions.get(joint['id'],0.)
            if joint['kind']=='prismatic':motion[:3,3]=axis*q
            elif joint['kind']=='revolute':
                motion[:3,:3]=Rotation.from_rotvec(axis*q).as_matrix()
                pivot=np.array(joint['pivot_m']);motion[:3,3]=pivot-motion[:3,:3]@pivot
            parent_rest=np.eye(4);parent_rest[:3,3]=-np.array(links[parent]['origin_m'])
            matrix=solve(parent)@parent_rest@motion@matrix
        result[name]=matrix;return matrix
    for name in links:solve(name)
    return result

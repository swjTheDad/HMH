"""Blender side of opening.cut (run by Blender, never imported): the boolean difference of one closed mesh and closed
cutters, in turn, with Blender's exact solver; every result triangle keeps where it came from.

    blender --background --factory-startup --python blender_cut.py -- IN.npz OUT.npz

IN.npz: base_v (n, 3), base_f (m, 3); cutters k = 0.. as cut{k}_v, cut{k}_f and cut{k}_role (a role id >= 1 per
triangle). OUT.npz: vertices, faces (triangles) and source (per triangle: 0 = the base's own surface, otherwise the role
id of the cutter face it lies on). The exact solver carries a face's material over from the operand when the base holds
the same material, so every object here holds one material per role id, the base all of its faces on material 0."""
import json
import sys

import bmesh
import bpy


def mesh_object(name, vertices, faces, materials, slots):
    me = bpy.data.meshes.new(name)
    me.from_pydata(vertices, [], faces)
    me.update()
    for m in materials:
        me.materials.append(m)
    me.polygons.foreach_set('material_index', [int(s) for s in slots])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def main(src, dst):
    if src.endswith('.json'):
        with open(src, 'r', encoding='utf-8') as f:
            data = json.load(f)
        base_v = data['base_v']
        base_f = data['base_f']
        cutter_rows = [(c['v'], c['f'], c['role']) for c in data['cutters']]
    else:
        import numpy as np
        z = np.load(src, allow_pickle=False)
        cutters = sorted(int(k[3:-2]) for k in z.files if k.startswith('cut') and k.endswith('_v'))
        base_v = z['base_v'].tolist()
        base_f = z['base_f'].tolist()
        cutter_rows = [(z[f'cut{k}_v'].tolist(), z[f'cut{k}_f'].tolist(), z[f'cut{k}_role'].tolist()) for k in cutters]

    roles = max([max(r) for _, _, r in cutter_rows if r] + [0])
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    materials = [bpy.data.materials.new(f'source_{i}') for i in range(roles + 1)]
    base = mesh_object('base', base_v, base_f, materials, [0] * len(base_f))
    for k, (cv, cf, cr) in enumerate(cutter_rows):
        cutter = mesh_object(f'cut{k}', cv, cf, materials, cr)
        cutter.hide_render = cutter.hide_viewport = True
        mod = base.modifiers.new(f'cut{k}', 'BOOLEAN')
        mod.operation, mod.solver, mod.object = 'DIFFERENCE', 'EXACT', cutter
    evaluated = base.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(evaluated.to_mesh())
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.index_update()
    vertices = [[float(v.co[0]), float(v.co[1]), float(v.co[2])] for v in bm.verts]
    faces = [[int(v.index) for v in f.verts] for f in bm.faces]
    source = [int(f.material_index) for f in bm.faces]
    if dst.endswith('.json'):
        with open(dst, 'w', encoding='utf-8') as f:
            json.dump({'vertices': vertices, 'faces': faces, 'source': source}, f)
    else:
        import numpy as np
        np.savez(dst, vertices=np.array(vertices, float), faces=np.array(faces, np.int64).reshape(-1, 3),
                 source=np.array(source, np.int64))


if __name__ == '__main__':
    main(*sys.argv[sys.argv.index('--') + 1:])

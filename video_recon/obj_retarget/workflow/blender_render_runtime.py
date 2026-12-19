"""Blender-only calibrated mesh rendering, loaded by the installed MCP server.

No Torch, MuJoCo, prediction or pose optimization. Jobs supply actual vertices,
fixed asset poses and calibrated cameras. Each output is a native render.
"""
import json
from pathlib import Path
import numpy as np


def apply_object_materials(obj, data):
    """Assign authored colours to existing polygons, without editing geometry."""
    if 'object_material_ids' not in data:
        return
    import bpy
    ids = np.asarray(data['object_material_ids'])
    palette = np.asarray(data['object_palette'])
    if (ids.shape != (len(obj.data.polygons),) or not np.issubdtype(ids.dtype, np.integer)
            or palette.ndim != 2 or palette.shape[1] != 3 or not len(palette)
            or not np.isfinite(palette).all() or np.any(palette < 0) or np.any(palette > 1)
            or np.any(ids < 0) or np.any(ids >= len(palette))):
        raise ValueError('Invalid fixed-object face materials')
    obj.data.materials.clear()
    for i, color in enumerate(palette):
        material = bpy.data.materials.new(obj.name + '_region_' + str(i))
        material.diffuse_color = (*map(float, color), 1.)
        obj.data.materials.append(material)
    obj.data.polygons.foreach_set('material_index', np.asarray(ids, np.int32))
    obj.data.update()


def run(request_path):
    import bpy
    import builtins
    from mathutils import Matrix, Vector
    from bpy_extras.object_utils import world_to_camera_view
    request = json.loads(Path(request_path).read_text())
    data = dict(np.load(request['data'], allow_pickle=False))
    if request.get('static_data'):
        with np.load(request['static_data'], allow_pickle=False) as static:
            data.update(dict(static))
    scene_name = request['scene_name']
    registry = getattr(builtins, 'OBJ_RETARGET_RENDER_SCENES', {})
    cached = registry.get(scene_name)
    if cached is None:
        scene = bpy.data.scenes.new(scene_name)
        bpy.context.window.scene = scene
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA'
        scene.render.film_transparent = True
        scene.display.render_aa = '16'
        scene.display.shading.light = 'STUDIO'
        scene.display.shading.studio_light = 'paint.sl'
        scene.display.shading.color_type = 'MATERIAL'
        # Environment-only comparison images should show the supplied geometry,
        # without studio-light shadows being mistaken for contact boundaries.
        environment_only = not len(data['vertices'][0]) and not len(data['object_vertices'])
        scene.display.shading.show_shadows = not environment_only
        scene.display.shading.show_cavity = True
        scene.display.shading.cavity_type = 'BOTH'
        scene.view_settings.view_transform = 'Standard'
        scene.world = bpy.data.worlds.new(scene_name + '_world')
        scene.world.color = (.045, .05, .065)
        def mesh(name, vertices, faces, color):
            geometry = bpy.data.meshes.new(name)
            geometry.from_pydata(np.asarray(vertices).tolist(), [], np.asarray(faces).tolist())
            geometry.update()
            ob = bpy.data.objects.new(name, geometry); scene.collection.objects.link(ob)
            material = bpy.data.materials.new(name + '_material'); material.diffuse_color = (*color, 1.)
            ob.data.materials.append(material)
            for poly in geometry.polygons: poly.use_smooth = True
            return ob
        hand = mesh('REVIEW_HANDS', data['vertices'][0], data['faces'], (.36, .60, .82))
        fixed = mesh('FIXED_OBJECT', data['object_vertices'], data['object_faces'], (.88, .43, .085))
        apply_object_materials(fixed, data)
        fixed.hide_select = True
        environment = []
        for i, entry in enumerate(request.get('environment',[])):
            ob = mesh('ENVIRONMENT_'+str(i),entry['vertices'],entry['faces'],entry['color'])
            if environment_only:
                for poly in ob.data.polygons: poly.use_smooth = False
            environment.append(ob)
        camera = bpy.data.objects.new('CALIBRATED_CAMERA', bpy.data.cameras.new('OriginalCameraCrop'))
        scene.collection.objects.link(camera)
        camera.matrix_world = Matrix(np.diag([1., -1., -1., 1.]).tolist())
        camera.data.sensor_fit = 'HORIZONTAL'; camera.data.sensor_width = 36
        camera.data.clip_start = .0001; camera.data.clip_end = 1000
        scene.camera = camera
        cached = (scene, hand, fixed, camera, environment)
        registry[scene_name] = cached; builtins.OBJ_RETARGET_RENDER_SCENES = registry
    scene, hand, fixed, camera, environment = cached
    bpy.context.window.scene = scene
    rows = []
    for i, job in enumerate(request['jobs']):
        width, height = job['size']; k = data['intrinsics'][i]
        scene.render.resolution_x = width; scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
        aspect = float(k[0,0] / k[1,1])
        scene.render.pixel_aspect_x = max(1., 1./aspect); scene.render.pixel_aspect_y = max(1., aspect)
        camera.data.lens = float(k[0,0] * 36 / width)
        camera.data.shift_x = float((width / 2 - k[0,2]) / width)
        camera.data.shift_y = float((k[1,2] - height / 2) / width * aspect)
        fixed.matrix_world = Matrix(data['object_poses'][i].tolist())
        for ob in environment: ob.matrix_world = Matrix(job['world_to_camera'])
        vertices = data['vertices'][i]
        hand.hide_render = not job.get('human_visible', True)
        hand.data.vertices.foreach_set('co', np.ascontiguousarray(vertices, dtype=np.float32).ravel())
        hand.data.update(); bpy.context.view_layer.update()
        # Fit clipping to the complete visible geometry, not just the camera
        # calibration samples. A .0001..1000 range loses centimetre-scale depth
        # precision for the distant weak-perspective AnyHand camera, producing
        # false triangle cracks/shadow acne on an otherwise unchanged hand.
        object_camera = data['object_vertices'] @ data['object_poses'][i,:3,:3].T + data['object_poses'][i,:3,3]
        geometry = [object_camera]
        if not hand.hide_render: geometry.append(vertices)
        if environment:
            transform = np.asarray(job['world_to_camera'])
            geometry.extend(np.asarray(e['vertices']) @ transform[:3,:3].T + transform[:3,3]
                            for e in request.get('environment',[]))
        depths = np.concatenate(geometry)[:,2]
        positive = depths[depths > 0]
        camera.data.clip_start = max(.0001, float(positive.min())*.5) if len(positive) and np.all(depths > 0) else .0001
        camera.data.clip_end = max(camera.data.clip_start+1., float(positive.max())*1.5) if len(positive) else 1000.
        # Verify calibration against both meshes, including non-square pixels.
        object_points = data['object_vertices'][::max(1, len(data['object_vertices'])//12)]
        pose = data['object_poses'][i]
        object_points = object_points @ pose[:3,:3].T + pose[:3,3]
        points = np.concatenate([vertices[::max(1,len(vertices)//12)], object_points])
        points = points[points[:,2] > .0001]
        # Close-up cameras can put distant body vertices almost on the camera
        # plane, millions of pixels outside the image. Blender's float32 view
        # math loses absolute pixel precision there. Check visible mesh samples
        # plus a full-image calibration grid, retaining the same .05px bound.
        if len(points):
            uv = points @ k.T; uv = uv[:,:2] / uv[:,2:]
            points = points[(uv[:,0]>=0)&(uv[:,0]<=width)&(uv[:,1]>=0)&(uv[:,1]<=height)]
        grid = np.array([[x,y,1.] for x in (0.,width/2,width) for y in (0.,height/2,height)])
        points = np.concatenate([points, grid @ np.linalg.inv(k).T])
        error = 0.
        if len(points):
            expected = points @ k.T; expected = expected[:,:2] / expected[:,2:]
            projected = np.array([[p.x*width, (1-p.y)*height] for p in
                                 [world_to_camera_view(scene, camera, Vector(x)) for x in points]])
            error = float(np.abs(projected - expected).max())
            if error > .05: raise ValueError('Blender camera projection mismatch: ' + str(error))
        path = Path(job['path']); path.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        rows.append(dict(path=str(path), frame=job.get('frame'), view=job.get('view'),
                         size=[width,height], display_size=job['display_size'], source_projection_max_error_pixels=error,
                         clip_start=float(camera.data.clip_start),clip_end=float(camera.data.clip_end)))
    if request.get('save_blend'):
        bpy.data.libraries.write(request['save_blend'],{scene},fake_user=True,compress=True)
    report = dict(renderer='blender-mcp', engine=scene.render.engine, images=rows,
                  object_appearance=request.get('object_appearance'),
                  geometry_scale_changed=request.get('human_registration_scale_multiplier',1.)!=1.,
                  human_registration_scale_multiplier=request.get('human_registration_scale_multiplier',1.), accepted=False)
    Path(request['receipt']).write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(renderer='blender-mcp', images=len(rows), receipt=request['receipt'])))

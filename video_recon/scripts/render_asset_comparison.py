"""Render raw generated meshes as a contact sheet and synchronized turntables.

Display transforms only center and uniformly scale the asset, with a declared
up axis. Exported original geometry is never edited by this preview script.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw


def camera_pose(azimuth, elevation):
    eye = 4*np.array([np.cos(elevation)*np.sin(azimuth),
                     -np.cos(elevation)*np.cos(azimuth), np.sin(elevation)])
    z = eye/np.linalg.norm(eye)
    x = np.cross([0,0,1],z); x /= np.linalg.norm(x)
    y = np.cross(z,x)
    pose = np.eye(4); pose[:3,:3] = np.stack([x,y,z],axis=1); pose[:3,3] = eye
    return pose


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--meshes', nargs='+', required=True)
    p.add_argument('--labels', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--up-axis', choices=['x','y','z'], default='y')
    a = p.parse_args()
    import pyglet
    pyglet.options["shadow_window"] = False
    import pyrender
    if len(a.meshes) != len(a.labels): raise ValueError('One label per mesh is required')
    a.output.mkdir(parents=True, exist_ok=False)
    renderer = pyrender.OffscreenRenderer(640,480)
    scenes = []
    for path in a.meshes:
        mesh = trimesh.load(path,force='mesh',process=False)
        mesh.vertices -= mesh.bounds.mean(axis=0)
        mesh.vertices *= 2/max(mesh.extents)
        if a.up_axis == 'y': mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        elif a.up_axis == 'x': mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[0,1,0]))
        material = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.47,0.48,0.50,1],
                    metallicFactor=0.25,roughnessFactor=0.6,doubleSided=True)
        scene = pyrender.Scene(bg_color=[0.94,0.94,0.95,1],ambient_light=[0.45,0.45,0.45])
        scene.add(pyrender.Mesh.from_trimesh(mesh,material=material,smooth=False))
        cam = scene.add(pyrender.OrthographicCamera(xmag=1.35,ymag=1.0125))
        light = scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=2.6))
        scenes.append((scene,cam,light))

    def render(index, azimuth, elevation):
        scene,cam,light=scenes[index]; pose=camera_pose(azimuth,elevation)
        scene.set_pose(cam,pose); scene.set_pose(light,pose)
        rgb,_=renderer.render(scene)
        panel=Image.fromarray(rgb)
        draw=ImageDraw.Draw(panel); draw.rectangle((0,0,640,34),fill='white')
        draw.text((14,10),a.labels[index],fill='black')
        return panel

    views=[(0,20),(45,20),(90,20),(135,35),(0,85),(0,-65)]
    sheet=Image.new('RGB',(640*len(scenes),480*len(views)),'white')
    for row,(az,el) in enumerate(views):
        for col in range(len(scenes)):
            panel=render(col,np.radians(az),np.radians(el))
            panel.save(a.output/f'mesh_{col}_view_{row}.png')
            sheet.paste(panel,(640*col,480*row))
    sheet.save(a.output/'comparison.jpg',quality=93)
    mp4=a.output/'turntable_comparison.mp4'
    intermediate=a.output/'turntable_intermediate.mp4'
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),24,(640*len(scenes),480))
    if not writer.isOpened(): raise RuntimeError('Cannot create video')
    for frame in range(144):
        panels=[np.array(render(i,2*np.pi*frame/144,np.radians(25))) for i in range(len(scenes))]
        writer.write(cv2.cvtColor(np.concatenate(panels,axis=1),cv2.COLOR_RGB2BGR))
    writer.release(); renderer.delete()
    subprocess.run(['ffmpeg','-v','error','-i',str(intermediate),'-c:v','libx264',
                    '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],check=True)
    intermediate.unlink()
    (a.output/'preview.json').write_text(json.dumps(dict(meshes=a.meshes,labels=a.labels,
           up_axis=a.up_axis,normalization='display only: bbox centered, longest extent 2',
           views_azimuth_elevation_deg=views,video=str(mp4)),indent=2)+'\n')
    print(a.output/'comparison.jpg'); print(mp4)


if __name__ == '__main__':
    main()

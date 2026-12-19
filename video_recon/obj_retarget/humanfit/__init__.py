"""humanfit: a whole SMPL-X person (body and hands) on an accepted object trajectory.

From first principles, after the object stage the camera, the scene and the object's
trajectory are fixed. What is left is one person (one body shape and size) and their
pose in every frame, so that
- the image agrees: body keypoints and the person's silhouette;
- basic physics holds: planted feet on the floor without sliding, nothing inside the
  floor, walls or object, and a hand that holds the object wraps it with its fingers
  on the surface;
- motion is smooth.

While a hand holds the object, where it is follows from the object: the hand's image lands
on the object, so a ray through it meets the object's surface. How the hand holds it (its
turn on the object, how far each finger curls, which digits touch) the geometry does not
decide; the image does. At keyframes an image model (AnyHand on the agent's clear reference)
gives the hand's articulation and orientation, and the agent may add which digits touch:
the hand keys. A grip is a hand pose in the object's frame; a holding interval has one per
key (it moves between them) or one without keys. The body must reach that hand. So the
order is:

1. hand keys: AnyHand at the keyframes in the person's own SMPL-X hand, with the contact
   estimates;
2. scale: the body (one shape, one size for the clip) on the image, the floor and the
   holding hands' rough place on the object, with a free size;
3. grasp: per holding key (or interval) and hand, a grip on the object: placed on any side,
   turned as the key shows, fingers closed toward the key's curl until they meet the surface,
   the key's evidence (turn, keypoints, finger angles) weighed against the surface;
4. track: between the grips, every holding frame's hand on the object, solved over time
   (no penetration, contacts kept, smooth, on the wrist keypoints);
5. fit: body, wrists and fingers together, holding hands on their tracked grips, free hands
   on their keys;
6. audit: general checks (reach, depth against the depth map on visible surfaces, finger
   contact, penetration, hand shape, agreement with the keys, foot slide, image residuals,
   jumps) with frames and numbers;
7. export: the SMPL-X motion with boards for review.

Modules: clip (inputs), body (SMPL-X and the hands' anatomy), hands (hand keys), objects
(object geometry), grasp, track, fit, audit, boards, export, pipeline (and __main__ for the CLI).
"""

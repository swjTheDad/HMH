"""Source frame IDs are sequential decode indices, never approximate seeks."""
import cv2


def read_frames(video, frame_ids):
    ids = sorted(set(frame_ids))
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError('Expected nonempty nonnegative integer source frame IDs')
    cap = cv2.VideoCapture(str(video))
    wanted = set(ids)
    result = {}
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open source video: {video}')
        # VFR/timebase rounding can make CAP_PROP_POS_FRAMES return a nearby
        # frame. Decode from zero, matching SAM3, DA3 and observations.build.
        for frame_id in range(ids[-1] + 1):
            if not cap.grab():
                raise ValueError(f'Cannot sequentially decode source frame {frame_id}')
            if frame_id in wanted:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f'Cannot retrieve source frame {frame_id}')
                result[frame_id] = bgr
    finally:
        cap.release()
    return result


class SourceVideo:
    """cv2.VideoCapture with exact frame access: set(CAP_PROP_POS_FRAMES, f) then read()
    returns sequential decode frame f, the frame numbering of SAM3, DA3 and the
    observations. OpenCV's own seek returns a nearby frame on many phone videos (a large
    share of their frames can come back one frame early), which makes a
    moving object look misplaced on review boards. Forward access keeps decoding; going
    back reopens the video."""

    def __init__(self, video):
        self.video = str(video)
        self.cap = cv2.VideoCapture(self.video)
        self.position, self.target = 0, None

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return self.cap.get(prop)
        return float(self.position if self.target is None else self.target)

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return self.cap.set(prop, value)
        self.target = int(value)
        return True

    def _seek(self):
        if self.target is None:
            return True
        if self.target < self.position:
            self.cap.release()
            self.cap, self.position = cv2.VideoCapture(self.video), 0
        while self.position < self.target:
            if not self.cap.grab():
                return False
            self.position += 1
        self.target = None
        return True

    def grab(self):
        ok = self._seek() and self.cap.grab()
        self.position += bool(ok)
        return ok

    def retrieve(self):
        return self.cap.retrieve()

    def read(self):
        if not self._seek():
            return False, None
        ok, frame = self.cap.read()
        self.position += bool(ok)
        return ok, frame

    def release(self):
        self.cap.release()


def sheets(video, output, every=5, first=0, last=None, columns=6, width=320, crop=None, frame_ids=None):
    """Numbered contact sheets of the source (every `every`-th frame of [first, last], or just `frame_ids`),
    36 frames per JPEG: for watching a whole clip quickly. crop: x0, y0, x1, y1 in source pixels."""
    import numpy as np
    from pathlib import Path
    cap = cv2.VideoCapture(str(video)); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    if frame_ids:
        ids = sorted(set(int(f) for f in frame_ids))
        if ids[0] < 0 or ids[-1] >= count:
            raise ValueError(f'frames outside the video (0-{count - 1})')
    else:
        last = count - 1 if last is None else min(last, count - 1)
        ids = list(range(first, last + 1, every))
        if ids[-1] != last:
            ids.append(last)
    frames = read_frames(video, ids)
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for f in ids:
        image = frames[f]
        if crop:
            x0, y0, x1, y1 = map(int, crop); image = image[y0:y1, x0:x1]
        image = cv2.resize(image, (width, max(1, round(image.shape[0] * width / image.shape[1]))), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (70, 22), (0, 0, 0), -1)
        cv2.putText(image, f'f{f}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    paths, per = [], columns * 6
    height = max(t.shape[0] for t in tiles)
    for page in range(0, len(tiles), per):
        rows = []
        chunk = tiles[page:page + per]
        for r in range(0, len(chunk), columns):
            row = [np.pad(t, ((0, height - t.shape[0]), (0, 0), (0, 0))) for t in chunk[r:r + columns]]
            row += [np.zeros_like(row[0])] * (columns - len(row))
            rows.append(np.concatenate(row, 1))
        path = out / f'sheet_{ids[page]:06d}_{ids[min(page + per, len(ids)) - 1]:06d}.jpg'
        cv2.imwrite(str(path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(str(path))
    return dict(sheets=paths, frames=len(ids), video_frames=count)


def export(video, output, frame_ids, crop=None, scale=1.):
    """Source frames by number (exact decode order) as PNGs, optionally cropped and enlarged, for close looks."""
    from pathlib import Path
    out = Path(output); out.mkdir(parents=True, exist_ok=True); paths = []
    for f, image in sorted(read_frames(video, frame_ids).items()):
        if crop:
            x0, y0, x1, y1 = map(int, crop); image = image[y0:y1, x0:x1]
        if scale != 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        path = out / f'frame_{f:06d}.png'; cv2.imwrite(str(path), image); paths.append(str(path))
    return dict(frames=paths)


def stamped(video, output, crop=None, width=960):
    """Frame-stamped MP4 decoded sequentially from zero (exact 0-based frame numbering matching observations)
    with true source presentation timestamps (PTS) both burned into each frame label and preserved in the MP4 stream."""
    from fractions import Fraction
    from pathlib import Path
    import subprocess
    from .video_task.delivery import check_video, pts_filter, timeline
    out = Path(output)
    if out.suffix.lower() != '.mp4':
        out = out / 'stamped.mp4'
    out.parent.mkdir(parents=True, exist_ok=True)
    source = None
    try:
        source = timeline(video)
    except Exception:
        source = None
    cap = SourceVideo(str(video))
    fps = (source['fps'] if source else None) or cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (fps > 0):
        fps = 30.0
    tb = float(Fraction(*source['time_base'])) if source else None
    pts = source['pts'] if source else None
    proc = None
    count = 0
    w_out = h_out = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if crop:
                x0, y0, x1, y1 = map(int, crop)
                image = image[max(0, y0):y1, max(0, x0):x1]
            h, w = image.shape[:2]
            if width and w > width:
                scale = width / float(w)
                w, h = int(round(w * scale)), int(round(h * scale))
            w_even, h_even = max(2, w & ~1), max(2, h & ~1)
            if (w_even, h_even) != image.shape[1::-1]:
                image = cv2.resize(image, (w_even, h_even), interpolation=cv2.INTER_AREA)
            font_scale = max(0.55, min(1.1, h_even / 540.0 * 0.7))
            thick = max(1, int(round(font_scale * 2)))
            t_sec = ((int(pts[count]) - int(pts[0])) * tb) if (pts is not None and count < len(pts)) else (count / fps)
            label = f'f{count}  ({t_sec:.3f}s)'
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            cv2.rectangle(image, (0, 0), (tw + 14, th + base + 12), (0, 0, 0), -1)
            cv2.putText(image, label, (7, th + 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)
            if proc is None:
                w_out, h_out = w_even, h_even
                cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                       '-s', f'{w_out}x{h_out}', '-r', f'{fps:.6f}', '-i', '-']
                if source is not None:
                    num, den = source['time_base']
                    cmd += ['-vf', pts_filter(pts, source['time_base']), '-vsync', '0',
                            '-enc_time_base', f'{num}:{den}', '-video_track_timescale', str(den)]
                cmd += ['-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(out)]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            proc.stdin.write(image.tobytes())
            count += 1
        if proc is None:
            raise ValueError(f'No decodable frames in video: {video}')
        proc.stdin.close()
        err = proc.stderr.read().decode('utf-8', 'replace')
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'ffmpeg stamped video failed ({rc}): {err[-400:]}')
    finally:
        cap.release()
        if proc is not None and proc.poll() is None:
            proc.kill()
    if source is not None and count == len(pts):
        check_video(out, source)
    return dict(video=str(out.resolve()), frames=count, fps=round(float(fps), 4), size=[w_out, h_out],
                pts_verified=bool(source is not None and count == len(pts)))


def main(argv=None):
    """python -B -m obj_retarget.video_frames sheets VIDEO OUT [--every 5] [--first A] [--last B] [--frames 56,58,60]
                                                     [--crop x0,y0,x1,y1] [--columns 6] [--width 320]
    python -B -m obj_retarget.video_frames export VIDEO OUT --frames 10,11,12 [--crop x0,y0,x1,y1] [--scale 2]
    python -B -m obj_retarget.video_frames stamped VIDEO OUT.mp4 [--crop x0,y0,x1,y1] [--width 960]"""
    import argparse, json
    p = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['sheets', 'export', 'stamped']); p.add_argument('video'); p.add_argument('output')
    p.add_argument('--every', type=int, default=5); p.add_argument('--first', type=int, default=0); p.add_argument('--last', type=int)
    p.add_argument('--columns', type=int, default=6); p.add_argument('--width', type=int, default=None)
    p.add_argument('--frames'); p.add_argument('--crop'); p.add_argument('--scale', type=float, default=1.)
    a = p.parse_args(argv)
    crop = [int(v) for v in a.crop.split(',')] if a.crop else None
    if a.command == 'sheets':
        frames = [int(f) for f in a.frames.split(',')] if a.frames else None
        value = sheets(a.video, a.output, a.every, a.first, a.last, a.columns, a.width or 320, crop, frames)
    elif a.command == 'stamped':
        value = stamped(a.video, a.output, crop, a.width or 960)
    else:
        if not a.frames:
            p.error('export needs --frames')
        value = export(a.video, a.output, [int(f) for f in a.frames.split(',')], crop, a.scale)
    print(json.dumps(value, indent=1))


if __name__ == '__main__':
    main()

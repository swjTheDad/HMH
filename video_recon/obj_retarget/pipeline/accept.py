"""What each main-preparation stage must deliver before the next one starts (docs/design/STAGED_PIPELINE.md, section 2).

problems() returns the gaps of one attempt, in words a model can act on; an empty list accepts it. A model stage also
needs valid decision records for its decision points and a summary.json (unless its outputs name its report: the
video stage). These checks read the stages' outputs; they judge nothing a model should.
"""
import json
from collections import Counter
from pathlib import Path

from .decisions import load, missing, sha256

STATES = ('rest', 'held', 'contact', 'occluded', 'out_of_frame', 'absent')  # timeline: the object in each segment
APPLY = dict(masks='masks_apply')  # a batch step after every video of the stage is accepted


def read(path, default=None):
    path = Path(path) if path else None
    return json.loads(path.read_text()) if path and path.is_file() else default


def problems(run, stage, item, attempt):
    folder = Path(attempt['dir'])
    found, records = [], []
    if stage.run == 'agent':
        records, bad = load(folder / 'decisions')
        found += bad + missing(records, stage.points, run.videos() if stage.scope == 'batch' else [item])
        for p in stage.points:      # an approval that rejects is no approval (seeds_review: accept or reopen, its own check)
            mine = [r for r in records if r.get('point') == p.name and r.get('kind') == 'approve']
            if p.kind == 'approve' and stage.id != 'seeds_review' and mine and mine[-1].get('verdict') != 'accept':
                found.append(f"{p.name}（approve）的 verdict 是 {mine[-1].get('verdict')}：这一阶段自己没通过的结果不能交给下游。"
                             '修好再 accept；修不好就如实结束，写清缺什么')
        if stage.summary and not (folder / 'summary.json').is_file():
            found.append('A/summary.json 缺：一页以内的摘要（做了什么、结果、看过的图、遗留问题）')
    try:
        out = read(folder / 'outputs.json')
    except ValueError as error:                     # an agent's broken file: its problem to fix, not the loop's
        return found + [f'A/outputs.json 不是合法的 JSON（{error}）']
    if out is None:
        return found + ['A/outputs.json 缺']
    return found + CHECKS[stage.id](run, item, out, records)


def files(out, *keys):
    return [f'outputs.json 的 {k} 不是存在的文件或目录: {out.get(k)}' for k in keys if not out.get(k) or not Path(out[k]).exists()]


def intake(run, item, out, records):
    videos = read(out.get('videos'), {})
    # every later stage addresses frames by number: a container that declares another count than decodes (a damaged
    # index, a variable frame rate muxed badly) fails the workflow's own decode later, without naming this cause
    declared = [f"{v}: 容器声明 {p['declared_frames']} 帧，实际解码出 {p['frames']} 帧：帧号对不上，后面的阶段会失败。"
                '先把它转码成恒定帧率、索引完整的文件，再用新文件建批次'
                for v, p in videos.items() if p.get('frames') and p.get('declared_frames', 0) > 0 and p['declared_frames'] != p['frames']]
    return files(out, 'videos') + [f'{v}: 不能解码或没有帧' for v in run.videos() if not videos.get(v, {}).get('frames')] + \
        declared + [f'{v}: 缺全片缩略图板' for v in run.videos() if not Path(out.get('sheets', {}).get(v, '')).is_file()]


def timeline(run, item, out, records):
    n = read(run.outputs('intake').get('videos'), {}).get(item, {}).get('frames', 0)
    rows = [r for r in records if r.get('point') == 'timeline']
    if not rows:
        return []
    content, found = rows[-1].get('content') or {}, []
    if not str(content.get('prompt', '')).strip() or not str(content.get('object', '')).strip():
        found.append('timeline 的 content 要有 object（一句话）和 prompt（给分割模型的英文名词短语）')
    covered = set()
    for s in content.get('segments') or []:
        a, b = (s.get('frames') or [None, None])[:2]
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b < n) or s.get('object') not in STATES:
            found.append(f'segment {s.get("frames")}: frames 是 [a, b]（0 <= a <= b < {n}），object 取 {STATES}')
        else:
            covered |= set(range(a, b + 1))
    if len(covered) != n:
        found.append(f'segments 没有覆盖全部帧：缺 {n - len(covered)} 帧（第 0 到 {n - 1} 帧都要在某一段里）')
    sheet = run.outputs('intake').get('sheets', {}).get(item)
    if sheet and sheet not in {v.get('path') for v in rows[-1].get('viewed') or []}:
        found.append(f'timeline 的 viewed 里要有全片缩略图板 {sheet}')
    return found


def object_summary(run, item, out, records):
    found = [] if str(out.get('object_prompt', '')).strip() else ['outputs.json 的 object_prompt 为空']
    return found + ([] if out.get('surfaces') else ['outputs.json 的 surfaces（面的名词列表）为空'])


def perception(run, item, out, records):
    state = read(out.get('paths'), {})
    found = files(out, 'paths') + ([] if state.get('status') == 'complete' else ['precompute 没有完成'])
    rows = {r['id']: r for r in state.get('videos', [])}
    return found + [f'{v}: precompute 里缺这个视频' for v in run.videos() if v not in rows]


def masks(run, item, out, records):
    answer = read(out.get('answer'))
    if not isinstance(answer, dict) or answer.get('video') != item:
        return [f'outputs.json 的 answer 要指向这个视频（{item}）的答案文件']
    if answer.get('decision') == 'reanchor':
        record = (getattr(run, 'state', None) or {}).get('stages', {}).get('masks', {}).get('items', {}).get(item, {})
        earlier = [read(read(Path(a['dir']) / 'outputs.json', {}).get('answer'), {}) for a in record.get('attempts', [])[:-1]]
        if sum(e.get('decision') == 'reanchor' for e in earlier if isinstance(e, dict)) >= 2:
            return ['这个视频已经重框两轮了：这一轮选 keep（notes 写清剩下的缺陷在哪、哪些帧、为什么不影响后面的阶段）'
                    '或 exclude，不再重框']
        return anchor_problems(run, item, answer.get('anchors'))
    from ..batch_environment.precompute import validate_mask_answer
    try:
        validate_mask_answer(current_row(run, item), answer)
    except (ValueError, OSError) as error:
        return [f'{item}: mask 答案不能应用：{error}']
    return []


def anchor_problems(run, video, anchors):
    """Tracker seeds checked by the tool that will run them (batch_environment sam3_anchor)."""
    from ..batch_environment.data import video_info
    from ..batch_environment.precompute import sam3_anchor
    if not isinstance(anchors, list) or not anchors:
        return ['reanchor 的答案要有 anchors：[{frame, box 和/或 points、labels, notes}]']
    job = dict(id=video, **video_info(run.batch['videos'][video]['video']))
    found = []
    for i, anchor in enumerate(anchors):
        try:
            sam3_anchor(anchor, job)
        except (ValueError, TypeError, AttributeError) as e:
            found.append(f'anchors[{i}] SAM3 工具不接受（视频 {job["size"][0]}x{job["size"][1]}，{job["frames"]} 帧）：{e}')
    return found


def current_paths(run):
    """The masks registry the review works on: the latest apply's that finished, else the perception's."""
    entry = run.state['stages'].get('masks', {})
    for attempt in reversed(entry.get('apply', {}).get('attempts', [])):
        found = read(Path(attempt['dir']) / 'outputs.json', {}).get('paths')
        if found:
            return found
    return run.outputs('perception').get('paths')


def current_row(run, video):
    return next((r for r in read(current_paths(run), {}).get('videos', []) if r['id'] == video), {})


def _settings(run):
    return getattr(run, 'settings', None) or {}


def scene(run, item, out, records):
    """What the workflow takes (P6): the delivery's scene and one accepted registration per video, with its cameras."""
    found = files(out, 'definition', 'manifest', 'scene')
    registrations = read(out.get('definition'), {}).get('registrations', {})
    if _settings(run).get('frozen_assets'):
        accepted_vids = out.get('accepted_videos') or list(registrations.keys())
        if not accepted_vids:
            return found + ['frozen attach: no videos passed camera registration']
        for v in accepted_vids:
            reg = read(registrations.get(v), {})
            if reg.get('status') != 'accepted' and reg.get('review', {}).get('status') != 'accepted':
                found.append(f'{v}: 交付（definition 的 registrations）里没有已接受的配准文件')
            elif not Path(reg.get('cameras') or '').is_file():
                found.append(f'{v}: 配准文件缺相机（cameras）')
        return found
    for v in run.videos():
        reg = read(registrations.get(v), {})
        if reg.get('status') != 'accepted' and reg.get('review', {}).get('status') != 'accepted':
            found.append(f'{v}: 交付（definition 的 registrations）里没有已接受的配准文件')
        elif not Path(reg.get('cameras') or '').is_file():
            found.append(f'{v}: 配准文件缺相机（cameras）')
    verdicts = [r.get('verdict') for r in records if r.get('point') == 'scene']
    return found + ([] if 'accept' in verdicts else ['scene（approve）的 verdict 要是 accept 才能交付'])


def observations(run, item, out, records):
    found = files(out, 'workflow', 'config')
    for v in (run.active_videos() if hasattr(run, 'active_videos') else run.videos()):
        stages = read(Path(out.get('workflow', '')) / 'episodes' / v / 'state.json', {}).get('stages', {})
        lacking = [s for s in ('observations', 'human', 'environment') if stages.get(s, {}).get('status') != 'complete']
        if lacking:
            found.append(f'{v}: 工作流的 {lacking} 没有完成')
    return found


def limitations_backed(audit_path, records, what):
    audit = read(audit_path, {})
    status = audit.get('status')
    if status not in ('clean', 'clean_with_limitations'):
        return [f'{what}体检是 {status}：要么修好，要么每条 finding 记成限制后重跑体检']
    if status == 'clean_with_limitations' and not any(r.get('kind') == 'exception' for r in records):
        return [f'{what}体检有限制：每条限制写一条 exception 决策']
    return []


def asset(run, item, out, records):
    """The automatic asset stage: a published asset at its shared size and the export, both accepted by the tools'
    own checks (or a review): "accept" (corrected and checked) or "uncorrected" (the generated proportions with the size
    fitted, why in its acceptance). Audit findings and "uncorrected" do not block it: the seeds review sees them."""
    found = files(out, 'asset', 'audit', 'shared_scale', 'acceptance')
    if out.get('asset') and not read(Path(out['asset']) / 'object' / 'asset.json', {}).get('shared_scale'):
        found.append('outputs.json 的 asset 不是带统一尺寸发布的资产（object/asset.json 的 shared_scale 不是 true）')
    if out.get('acceptance') and read(out['acceptance'], {}).get('decision') not in ('accept', 'uncorrected'):
        found.append('自动检查没有通过：' + '；'.join(read(out['acceptance'], {}).get('refused', [])))
    status = read(out.get('shared_scale'), {}).get('status')
    if out.get('shared_scale') and status not in ('automatic_checks', 'sampled_visual_acceptance'):
        found.append(f'统一尺寸的状态是 {status}')
    return found


def tracking(handoff):
    """How the seed's own tracker judged its frames, from the handoff's per-frame diagnostics (its status of every
    frame; None without them): the counts, the longest stretch it calls a poor fit, and lost: of the frames it could
    judge (a confident mask to compare with) it calls at least as many a poor fit as tracked, or it could judge none.
    The tracker's own verdicts, counted: a hint of where to look, not a judgment of the seed."""
    path = (handoff.get('object_seed') or {}).get('tracking_diagnostics')
    rows = (read(path, {}) or {}).get('frames') if path else None
    if not rows:
        return None
    count = Counter(r.get('status') for r in rows)
    judged = count['tracked'] + count['poor_fit']
    longest = run_length = 0
    for r in rows:
        run_length = run_length + 1 if r.get('status') == 'poor_fit' else 0
        longest = max(longest, run_length)
    ious = sorted(r['iou_after'] for r in rows if r.get('status') in ('tracked', 'poor_fit'))
    return dict(frames=len(rows), tracked=count['tracked'], poor_fit=count['poor_fit'], weak_observation=count['weak_observation'],
                unobserved=count['unobserved'], longest_poor_fit=longest, median_iou=ious[len(ious) // 2] if ious else None,
                lost=judged == 0 or count['poor_fit'] >= count['tracked'])


def seeds(run, item, out, records):
    found = files(out, 'board')
    target_vids = run.active_videos() if hasattr(run, 'active_videos') else run.videos()
    if _settings(run).get('frozen_assets'):
        target_vids = [v for v in target_vids if v in (out.get('handoffs') or {})]
        if not target_vids:
            return found + ['frozen seeds: no videos produced a valid MoGe handoff']
    for v in target_vids:
        handoff = read(out.get('handoffs', {}).get(v), {})
        if handoff.get('observations', {}).get('depth', {}).get('source') != 'moge3':
            found.append(f'{v}: 没有换成 MoGe 深度的 handoff')
    return found


def seeds_review(run, item, out, records):
    if _settings(run).get('frozen_assets') and out.get('auto_approved'):
        return []
    approvals = [r for r in records if r.get('point') == 'seeds' and r.get('kind') == 'approve']
    upstream = [r for r in records if r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') in ('scene', 'mesh', 'seeds')]
    if _settings(run).get('frozen_assets'):
        bad_reopen = [r for r in records if r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') in ('object', 'scene', 'mesh', 'asset')]
        if bad_reopen:
            return ['frozen_assets 模式下禁止 reopen 冻结的上游资产（object/scene/mesh/asset）；单条初值问题请写 scope=<video> 的 exception 交由视频阶段或隔离处理']
    if upstream:                    # the scene, mesh, or seeds kinematics is what is wrong: redone with what the review found
        stages = {(r.get('target') or {}).get('stage') for r in upstream}
        if len(upstream) > 1 or any(r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') == 'asset' for r in records):
            return ['一轮只送回一个上游阶段：场景、网格或初值运动学重做后，下游都会重做（资产上已接受的形状/标定编辑会列为欠的，'
                    '下一轮种子审核再在新资产上请求）']
        if not all(str(r.get('why', '')).strip() for r in upstream):
            return [f'送回 {"、".join(sorted(stages))} 要写 why：看到了什么、证据（看板、精确解、plane_check、kinematics_board）、重做时要改什么']
        return []
    reopens = [r for r in records if r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') == 'asset']
    if len(reopens) > 1:
        return ['一轮只写一条资产 reopen：把这一轮所有的 edits 写进同一条（开口可以几个；标定写在最前，后面可以跟开口；'
                '形状只能带它自己的标定；部件计划只能单独一条）']
    if reopens and not any(r.get('edits') for r in reopens):
        # P7 is a computation: sent back as it was, it gives the same asset again
        return ['资产阶段是自动计算：不带 edits 的 reopen 只会算出同样的资产。要改资产，就在 reopen 里写 edits'
                '（opening：挖开口；plan：部件计划，可附带理由放宽 max_contour）。自动修正做不到的，'
                '写 seeds（approve）accept，并在 checks 里写明这个资产的限制，交给视频阶段']
    if reopens:                     # the asset goes back with what to do: what it gets next is reviewed then
        return []
    accepted = [r for r in approvals if r.get('verdict') == 'accept']
    if not accepted:
        return ['seeds（approve）要 accept，或写 reopen 把系统性错误送回去：资产（带 edits），或场景、网格（带 why 和证据）']
    # every opening the asset has (carved at a review's request, this round or an earlier one): its board must be among
    # what the accepting decision itself viewed
    boards = [e['board'] for e in run.outputs('asset').get('edits') or [] if e.get('board')]
    seen = {str(Path(v.get('path', '')).resolve()) for r in accepted for v in r.get('viewed') or []}
    found = [f'seeds（approve）的 viewed 要包括资产上每个开口的看板：{b}' for b in boards if str(Path(b).resolve()) not in seen]
    dropped = [d for d in run.outputs('asset').get('dropped_edits') or [] if not d.get('addressed_by')]
    if dropped and not any(r.get('point') == 'dropped_edits' for r in records):
        found.append(f'资产重做时有 {len(dropped)} 个以前接受的编辑没能沿用（outputs.json 的 dropped_edits，例如开口）：'
                     '写一条 point 为 dropped_edits 的决策，逐个说明怎么处理（reopen 资产重新请求，或者说明不再需要及依据）')
    # a seed its own tracker lost is not accepted by silence: the review looked at that video and says what becomes of it
    lost = {v: t for v, t in (run.outputs('seeds').get('tracking') or {}).items() if t and t.get('lost')}
    answered = {r.get('scope') for r in records if r.get('kind') == 'exception'}
    found += [f"{v}: 初值的跟踪器自己判定没跟上（能判断的帧里 poor_fit {t['poor_fit']} 帧、tracked {t['tracked']} 帧）。"
              f'打开它的初值板：是资产、网格或场景的系统性错误就 reopen；只是这一段跟丢，就写一条 scope 为 {v} 的 exception'
              '（failed_checks 写 seed_tracking，why 写看到了什么，impact 写视频阶段要从哪里重新求解）'
              for v, t in sorted(lost.items()) if v not in answered]
    return found


def asset_product(out):
    """The asset as later stages use it: its mesh, its one size and the poses of its rests."""
    info = read(Path(out['asset']) / 'object' / 'asset.json')
    scale, calibration = read(out.get('shared_scale'), {}) or {}, read(out.get('calibration'), {}) or {}
    return dict(mesh=info['mesh_sha256'], extent=info.get('mesh_extent'), size=info.get('source_scale'),
                grid=info.get('body_grid_step_mm'), shared=scale.get('shared_scale'), videos=scale.get('videos'),
                poses=calibration.get('poses'))


def mesh_product(out):
    return dict(mesh=sha256(out['mesh']))


PRODUCTS = dict(asset=asset_product, mesh=mesh_product)


def product(run, sid, item='batch'):
    """What a stage item last delivered, as a value that is the same when redoing it changed nothing (the orchestrator
    tells a send-back without effect by it): for a stage whose result is a computation's or a file (PRODUCTS). None
    for the other stages (a model's judgment is not compared) and for an item that delivered nothing readable."""
    make = PRODUCTS.get(sid)
    if make is None:
        return None
    try:
        return make(run.outputs(sid, item))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def video(run, item, out, records):
    if out.get('status') == 'blocked':        # a handoff package instead of a delivery (repair.py)
        from .repair import blocker_problems
        return blocker_problems(run.root, item, out)
    found = files(out, 'delivery', 'report')
    try:
        status = read(out.get('delivery'), {}).get('status')
    except ValueError:
        return found + ['outputs.json 的 delivery 不是合法的 JSON']
    if out.get('delivery') and status not in ('completed_self_reviewed', 'needs_review', 'dynamics_reviewed'):
        found.append(f'交付状态是 {status}：video_task finalize 之后再写 outputs.json')
    if not found and run is not None:
        found += current_delivery(run.root, item, out['delivery'])
    return found


def current_delivery(root, item, delivery):
    """The delivery the video's current session finalized and still holds valid, on its current handoff
    (repair.current_session): its delivery record read through the session (stale when what it rests on changed) names
    this very file. Not one of an earlier session or input, nor any file with the right status."""
    from .repair import current_session, read as tolerant
    from ..video_task.session import result
    session, handoff = current_session(root, item)
    manifest = tolerant(session / 'session.json', {}) or {}
    if handoff and manifest.get('input') != handoff:
        return ['本视频当前的会话不是在当前的 handoff 上开的：用当前 handoff 开的会话做完再交']
    try:
        record = result(session, 'delivery')
    except Exception as error:                                           # noqa: BLE001
        return [f'当前会话 {session} 没有有效的交付（{type(error).__name__}: {error}）：video_task finalize 之后再交']
    if not record.get('manifest') or Path(record['manifest']).resolve() != Path(delivery).resolve():
        return [f"outputs.json 的 delivery 不是当前会话 finalize 登记的那份（{record.get('manifest')}）"]
    return []


def delivery(run, item, out, records):
    prompts = Path(run.root) / 'prompts'
    target_vids = run.active_videos() if hasattr(run, 'active_videos') else run.videos()
    return files(out, 'launch', 'report') + [f'{v}: 缺 prompt' for v in target_vids if not (prompts / f'{v}.md').is_file()]


def mesh(run, item, out, records):
    """P6.5: a mesh file that loads with faces (a given one is accepted as given)."""
    found = files(out, 'mesh')
    if found:
        return found
    try:
        import trimesh
        m = trimesh.load(out['mesh'], force='mesh', process=False)
        if len(m.faces) < 100:
            found.append(f"outputs.json 的 mesh 只有 {len(m.faces)} 个面，不像一个物体")
        elif len(m.faces) > 50000:
            found.append(f'outputs.json 的 mesh 有 {len(m.faces)} 个面：交 scripts/prepare_mesh_lod.py 简化后的（约 1 万面），'
                         '原始网格会让 FoundationPose 渲染时显存不够')
    except Exception as e:                                                    # noqa: BLE001
        found.append(f'outputs.json 的 mesh 读不出来：{type(e).__name__}: {e}')
    return found


CHECKS = dict(intake=intake, models=perception, timeline=timeline, object=object_summary, perception=perception, masks=masks, scene=scene,
              observations=observations, mesh=mesh, asset=asset, seeds=seeds, seeds_review=seeds_review,
              delivery=delivery, video=video)


def audit_verdict(folder):
    """(verdict, reasons) of a T3 audit's approve decision on point 'audit'."""
    records, bad = load(folder)
    rows = [r for r in records if r.get('point') == 'audit' and r.get('kind') == 'approve']
    if bad or not rows:
        return 'reject', bad or ['审核没有写 audit（approve）决策']
    last = rows[-1]
    failed = [name for name, ok in (last.get('checks') or {}).items() if not ok]
    return last.get('verdict'), [last.get('reason', '')] + [f'没通过：{name}' for name in failed]

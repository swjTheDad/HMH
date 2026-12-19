"""Decision packets keep original evidence and group findings without deciding them.

The packet (packet.json: every finding, every board with its hash, every record template) stays on disk; what a step
prints of it is brief(): where it is, what comes next, and each finding group as its size, one example and the ids
that need a decision of their own. Whatever a tool prints stays in the agent's context for the rest of its session.
"""
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

from ..workflow.io import read, write
from .contract import bound, verify
from .session import digest, load, next_step, result

HARD = {'finger_crossing', 'finger_through', 'support', 'object_in_hand', 'hand_penetration', 'track_failed', 'hold_undeclared'}
IMAGE = {'.jpg', '.jpeg', '.png', '.webp'}


def groups(findings, semantics):
    grouped = {}
    for f in findings:
        interval = f.get('interval', f.get('span', []))
        side = f.get('side') or 'body'
        event = interval
        if interval and side in semantics.get('hands', {}):
            event = [[r['start'], r['end'], r['state']] for r in semantics['hands'][side]
                     if r['start'] <= interval[-1] and interval[0] <= r['end']]
        check=f.get('check', f.get('kind', 'unknown'))
        key = dict(part=f.get('joint') or side, event=event, cause=check)
        name = 'group_' + digest(key)[:12]
        g = grouped.setdefault(name, dict(id=name, **key, members=[], individual=[]))
        hard = bool(f.get('hard_failure') or check in HARD and f.get('tier') != 'soft')
        g['individual' if hard else 'members'].append(f['id'])
    return list(grouped.values())


def expand(findings, grouped, decisions, individual):
    """Bulk decisions never decide a hard member, even inside an otherwise benign group."""
    rows = {r['id']: dict(r) for r in individual}
    if len(rows) != len(individual):
        raise ValueError('Duplicate individual finding decision')
    known = {g['id']: g for g in grouped}
    for row in decisions:
        if row['id'] not in known:
            raise ValueError('Unknown finding group: ' + row['id'])
        for name in known[row['id']]['members']:
            if name in rows:
                raise ValueError('Finding decided more than once: ' + name)
            rows[name] = dict(row, id=name)
    hard = {name for g in grouped for name in g['individual']}
    if hard - rows.keys():
        raise ValueError('Hard findings need individual decisions: ' + ', '.join(sorted(hard - rows.keys())))
    from .validation import dispositions
    out = list(rows.values())
    dispositions(findings, out, 'humanfit')
    return out


def paths(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from paths(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from paths(v)
    elif isinstance(value, str) and value.startswith('/') and Path(value).is_file():
        yield Path(value).resolve()


def make(root, completed, output):
    root, output = Path(root), Path(output)
    state = next_step(root)
    value = dict(schema='video-decision/v1', session=str(root.resolve()), progress=state,
                 completed=completed, visual_answers_supplied_by_tool=False,
                 actions=[dict(command='record', stage=r['stage'], guide=r['guide']) for r in state['next']])
    current=load(root)['stages']
    value['dependencies']={s:current[s]['id'] for s in ('semantics','object','anyhand','baseline')
                           if s in current and current[s]['status']=='complete'}
    files = set(paths(completed))
    for item in completed:
        product=item.get('result', {})
        op=item.get('op')
        review=dict(actually_viewed=False,reviewer='',notes='',images=[])
        stage=None
        if op=='baseline':
            stage='baseline';review['images']=[bound(product['board'])]
            record=dict(motion=product['motion'],review=review)
        elif op=='anyhand':
            from .hands import reading_name
            stage='anyhand';review['images']=[bound(p) for p in product['boards']]
            record=dict(path=product['path'],review=review,readings=[dict(name=reading_name(r),decision='',notes='')
                          for r in read(product['path'])['items']])
        if stage:
            value['actions']=[a for a in value['actions'] if a.get('stage')!=stage]
            value['actions'].append(dict(command='record',stage=stage,request=dict(record=dict(stage=stage,result=record))))
        run = product.get('run')
        if item.get('op') in ('humanfit','humanfit_local','humanfit_review','humanfit_repair','joint_preview') and run and (Path(run) / 'audit.json').is_file():
            audit_path = Path(run) / 'audit.json'
            audit = read(audit_path)
            findings = audit.get('findings', [])
            value['humanfit'] = dict(run=str(run), audit=bound(audit_path), findings=findings,
                                      groups=groups(findings, result(root, 'semantics')))
            files.add(audit_path)
            files.update(p for p in (Path(run) / 'boards').glob('*.jpg'))
    value['boards'] = [bound(p) for p in sorted(files) if p.suffix.lower() in IMAGE]
    value['artifacts'] = [bound(p) for p in sorted(files) if p.suffix.lower() not in IMAGE]
    value['overview'] = str((output / 'overview.html').resolve())
    value['packet'] = str((output / 'packet.json').resolve())
    write(output / 'packet.json', value)
    sections = []
    for item in value['boards']:
        p = Path(item['path'])
        href = quote(str(p), safe='/')
        sections.append(f'<details><summary>{escape(p.name)}</summary><p>{escape(str(p))}<br>'
                        f'SHA256 {item["sha256"]}</p><a href="{href}">Open original pixels</a>'
                        f'<div class="pixels"><img loading="lazy" src="{href}" alt="{escape(p.name)}"></div></details>')
    for item in value['artifacts']:
        p=Path(item['path'])
        if p.suffix.lower()=='.mp4':
            sections.append(f'<details><summary>{escape(p.name)}: complete timeline</summary>'
                            f'<p>SHA256 {item["sha256"]}</p><div class="pixels">'
                            f'<video controls preload="none" src="{quote(str(p),safe="/")}"></video></div></details>')
    body = escape(str(value.get('humanfit', {}).get('groups', [])))
    (output / 'overview.html').write_text('<!doctype html><meta charset="utf-8"><title>Video decision</title>'
        '<style>body{font:16px sans-serif;margin:2em}details{margin:1em 0}.pixels{overflow:auto}'
        'img{max-width:none}pre{white-space:pre-wrap}</style><h1>Video decision</h1>'
        '<p>Expand evidence at its original resolution. Source, opposite views, worst frames and timeline boards '
        'retain separate links. This page makes no visual acceptance.</p><pre>' + body + '</pre>' + ''.join(sections))
    return value


RECEIPT_CHARS = 7000            # what a receipt may take of its reader's context; past it, deeper levels become counts
# what a receipt leaves in packet.json: hashes and identities (a request names files, the tools hash them), logs, and
# fields that say the same in every receipt
LEFT_OUT = ('sha256', 'packet_sha256', 'motion_sha256', 'bundle_sha256', 'identity', 'log', 'visual_answers_supplied_by_tool',
            'branch_identity', 'session_identity', 'parent_sha256', 'timing', 'timings')


WHOLE = ('individual',)         # lists a receipt never shortens: the findings to decide one by one


def short_paths(value, session, keep=4):
    """A result as a receipt carries it: paths under the session written from $S (under the video's folder: $V), which
    every video_task request accepts back (session.absolute); a file reference {path, sha256} as its path; hashes and
    logs left out (they are in packet.json); lists longer than keep as their count, first items and last (keep None:
    every list whole), except those named in WHOLE: what must be acted on item by item is never cut; long strings
    cut. Nothing here judges what matters: it says the same in fewer characters."""
    root = str(Path(session).resolve())
    folder = str(Path(session).resolve().parent)
    def walk(v):
        if isinstance(v, dict):
            if set(v) == {'path', 'sha256'}:
                return walk(v['path'])
            return {k: ([walk(x) for x in x_] if k in WHOLE and isinstance(x_, list) else walk(x_))
                    for k, x_ in v.items() if k not in LEFT_OUT}
        if isinstance(v, float):
            return float(f'{v:.4g}')
        if isinstance(v, (list, tuple)):
            if keep and len(v) > keep:
                return dict(count=len(v), first=[walk(x) for x in v[:keep - 1]], last=walk(v[-1]))
            return [walk(x) for x in v]
        if isinstance(v, str):
            for name, path in (('$S', root), ('$V', folder)):          # whole path components only
                if v == path or v.startswith(path + '/'):
                    v = name + v[len(path):]
                    break
            return v if len(v) <= 260 or v.startswith(('$S', '$V', '/')) else v[:260] + f'... [{len(v)} characters]'
        return v
    return walk(value)


def brief(packet):
    """What a step prints of its packet, made to be read once and acted on (a job's wait prints it whole): where the
    packet is, what the step did with each result's own fields, the boards and the look that reviews them, what comes
    next, and the findings by group (count, one example, the members that must be decided one by one). Paths are
    written from $S and $V (short_paths). Nothing is left out of packet.json; nothing is decided here."""
    from ..batch.jobs import brief as short
    session = packet['session']
    cut = lambda value: short_paths(value, session)
    progress = packet['progress']
    out = dict(receipt='video-decision/v1', S=session, V=str(Path(session).resolve().parent), packet=cut(packet['packet']))
    out['progress'] = dict(complete=progress.get('complete'), stale=progress.get('stale'),
                           next=[r['stage'] for r in progress.get('next', [])],
                           read=[f"{Path(r['file']).name}#{r['section']} lines {r['lines'][0]}-{r['lines'][1]}"
                                 for r in progress.get('read', [])],
                           **{k: short_paths(progress[k], session, keep=12) for k in ('object', 'frame_review', 'humanfit_runs', 'delivery', 'working_preview', 'joint_previews')
                              if progress.get(k)})
    state = out['progress'].get('object')
    def result(c):                      # the object's state is said once: an operation that returns it points there
        raw = c.get('result')
        if c.get('op') == 'handseq_solve' and isinstance(raw, dict) and raw.get('review_index'):
            summary = {k: raw[k] for k in ('hand_tracks', 'lines', 'timeline', 'review_index', 'review_windows', 'next')}
            summary['unresolved_flags'] = len(raw['flags'])
            return cut(summary)
        value = cut(raw)
        if state and isinstance(value, dict) and value.get('session') == state.get('session') and 'best' in value and 'queue' in value:
            return dict(same_as='progress.object', **{k: value[k] for k in ('seconds',) if k in value})
        return value
    out['completed'] = [dict({k: c[k] for k in ('command', 'op', 'stage') if k in c}, result=result(c))
                        for c in packet.get('completed', [])]
    out['actions'] = [a['stage'] + (': the record template is in packet.json: actions' if 'request' in a else '')
                      for a in packet.get('actions', []) if a.get('stage')]
    fit = packet.get('humanfit')
    if fit:
        by_id = {f['id']: f for f in fit['findings']}
        causes = {}                    # by cause: what to do about it is said once, its groups follow
        for g in fit['groups']:
            ids = g['members'] + g['individual']
            first = by_id.get(ids[0], {}) if ids else {}
            cause = causes.setdefault(g['cause'], dict(cause=g['cause'], route=str(first.get('route', ''))[:240], groups=[]))
            example = {k: first[k] for k in ('id', 'tier', 'interval', 'span', 'peak_frame') if k in first}
            if first.get('board'):
                example['board'] = Path(first['board']).name
            cause['groups'].append(dict(id=g['id'], part=g['part'], event=g['event'], count=len(ids), example=example,
                                        individual=g['individual']))
        out['humanfit'] = dict(run=fit['run'], audit=fit['audit'], findings=len(fit['findings']),
                               groups=len(fit['groups']), boards_in=str(Path(fit['run']) / 'boards'),
                               causes=list(causes.values()),
                               every_finding='packet.json: humanfit.findings (or the audit file): message, route, board')
    boards = packet.get('boards', [])
    folders = {}
    for b in boards:
        folders[cut(str(Path(b['path']).parent))] = folders.get(cut(str(Path(b['path']).parent)), 0) + 1
    out['boards'] = dict(count=len(boards), folders=folders)
    if len(boards) > 4:                 # a batch of boards is a look for a viewer, not images for this context
        out['boards']['look'] = (f"python -B -m obj_retarget.look new $V/work/looks/NAME --session $S --packet {out['packet']} "
                                 '--kind KIND --ask "..." [--match FOLDER]   (docs/LOOK.md)')
    if fit:                             # its groups name the findings to decide one by one (WHOLE); the rest in brief
        fit_brief = out['humanfit']
        causes = fit_brief.pop('causes')
        out['humanfit'] = dict(short_paths(fit_brief, session, keep=None),
                               causes=[dict(short_paths({k: v for k, v in c.items() if k != 'groups'}, session),
                                            groups=[short_paths(g, session, keep=6) for g in c['groups']]) for c in causes])
    if len(json.dumps(out, ensure_ascii=False)) > RECEIPT_CHARS:      # a result of many long fields: its deeper levels as counts
        out['completed'] = [dict(c, result=short(c.get('result'), 900)) for c in out['completed']]
        if len(json.dumps(out, ensure_ascii=False)) > RECEIPT_CHARS and 'object' in out['progress']:
            out['progress']['object'] = short(out['progress']['object'], 900)
    return out


def decide(root, request):
    packet = read(request['packet'])
    if Path(packet['session']).resolve() != Path(root).resolve():
        raise ValueError('Decision packet belongs to another session')
    fit = packet['humanfit']
    verify(fit['audit'])
    for row in packet['artifacts']:
        verify(row)
    current=load(root)['stages']
    if any(current.get(s,{}).get('status')!='complete' or current[s]['id']!=identity
           for s,identity in packet['dependencies'].items()):
        raise ValueError('Decision dependencies changed; request a current packet')
    findings=read(fit['audit']['path'])['findings']
    grouped=groups(findings,result(root,'semantics'))
    findings = expand(findings, grouped, request.get('groups', []), request.get('findings', []))
    return dict(stage='humanfit', result=dict(run=fit['run'], motion=str(Path(fit['run']) / 'motion.npz'),
                                            review=request['review'], findings=findings))

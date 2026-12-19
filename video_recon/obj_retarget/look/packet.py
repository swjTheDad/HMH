"""A look: images, a question, and what a fresh viewer needs to answer it, so that the looking happens outside the
context of the conversation that asked.

Why: a conversation reads its whole history again on every request. An image opened late in a long conversation is
paid for with a full re-read, stays until the client clears old tool results (which writes the whole remaining history
to the cache again), and the reasoning about it stays for good. A viewer (a subagent started for this one look) opens
the same images in a context of its own that ends with it; the caller keeps the verdicts.

    new LOOK ...   writes LOOK/look.json (the images with their hashes, the question) and one task file per viewer
                   (TASK.md, or TASK_1.md .. when the images are split so that no viewer holds too many)
    check LOOK     reads the viewers' answers (answer.json, answer_1.json ..), verifies that every image was answered
                   and is still the file that was listed, writes LOOK/review.json (the bound record of what was looked
                   at, by whom, and the verdicts) and prints the verdicts in brief

A record's review can name the look instead of listing images by hand (video_task: "review": {"look": LOOK}).
Nothing here decides: the viewer describes and flags, the caller judges and records.
"""
import json
import time
from pathlib import Path

from ..common import sha256
from ..workflow.io import read, write

SCHEMA, REVIEW = 'look/v1', 'look-review/v1'
VERDICTS = ('ok', 'problem', 'unclear')
IMAGE = {'.jpg', '.jpeg', '.png', '.webp'}
PER_VIEWER = 20                 # images one viewer holds at most, and
PER_VIEWER_TOKENS = 60_000      # about how many tokens of images: its own context stays small, and viewers run side by side
EXTRA = 3                       # source lookups a viewer may add of its own, unless the caller allows more (--extra)
TOKENS_PER_PIXEL = 1 / 750.     # what an image costs a reader, about (the client scales large ones down first)
LONG_EDGE = 2000

# How to read the common boards, said once here so that neither the caller nor the viewer opens a document for it.
# General descriptions of what the tools draw; the caller adds what this look needs with --legend.
LEGENDS = {
    'source': '原视频的联系表：每格左上角是帧号（所有阶段共用的帧号），按时间从左到右、从上到下。',
    'object': '物体轨迹的对照板：每帧并排放原图、物体网格叠在原图上（按相机投影）、以及侧视或俯视（看深度和是否站稳）；'
              '有几个候选时每个候选一列，列头写着它是哪个 run。叠加只说明投影对不对，前后远近要看侧视。',
    'object_video': '物体对比视频拆成的联系表：每格带帧号，原图和叠了物体的画面并排。',
    'baseline': '人体基线板：人体叠在原图上，以及场景里的人（另一个视角）。看身份和动作是否对，不看大小。',
    'active': '双手总览或细看板：原图裁剪按帧排列，左手蓝框、右手红框（解剖学的左右，不是画面左右）。',
    'anyhand': 'AnyHand 读数板：左边是它在参考图上读到的手（手腕和指根红色，拇指黄、食指绿、中指青、无名指蓝、小指紫，'
               '从指根画到指尖），右边是参考图本身。看每根手指是否落在参考图的同一根手指上、弯曲方向对不对、'
               '指根那一排是不是在手指从手掌长出来的地方。',
    'handseq': '双手序列的复查板：上面三张整帧，两只手框出来（左蓝右红）、物体描边；下面是这只手的六张近景，原图一行、'
               '解出来的手一行。先看整帧（哪只手在哪、身体哪面朝相机），再看近景。时间条（strips）是同一只手沿时间的裁剪。',
    'humanfit': '全身拟合的看板：overview 是原图叠加和侧视（身体和图像对不对、脚是否踩地、人是否前后倾）；hands 每个关键帧一行'
                '（参考图、读到的关键点、拟合的手和近景：手的朝向、哪些手指包住物体、有没有手指戳出去）；finding_NN 每类检查'
                '每只手一张，标着帧和数值；local_NN 是局部修复的修前、修后叠在原图上和侧视。',
    'result': '结果视频拆成的联系表：每格带帧号，含原图叠加、两个侧视角和双手近景。',
    'contact': '独立接触核对的看板：源帧和最终结果在同一帧并排，标着被比较的手和部位。',
}

TASK = """# 看图任务（一次性的看图员）

你是为这一件事新开的看图员：打开下面列出的每一张图，回答问题，把答案写进一个文件。你只看、只描述、只标记；
不修任何东西，不跑流水线的其他命令，不读仓库的文档和代码（需要的都在这一页；不够判断就在答案里说缺什么）。
提问的对话看不到你打开的图，只读你写的答案：所以要写具体（哪张图、哪几帧、哪个部位、朝哪个方向偏了多少），
没看清的写"看不清"，不要补成事实。

## 怎么看
- 清单里的每张图用 Read 打开一次，按顺序看；可以一条消息里并排打开两三张相邻的。清单以外的批次文件不要打开。
- 这件事的预算是每张图大约一次请求：Read 给你的已经是这张图能看到的全部细节（清单里标 * 的除外：它的长边超过
  {edge} 像素，被缩小了，只有这种图才值得裁剪放大），所以不要为了"再确认一下"去裁剪、重开同一张图。
  看完一张就在心里定下它的结论，全部看完后一次写出答案文件。
- 先大形后细节：整体范围、位置、朝向、两端和极值点、主要结构和比例，然后才是局部接触。
- 原图（源视频帧）是唯一的参照；叠加、渲染、数值都只是待检查的结果。画面上重叠不等于接触：有侧视或俯视就看它们。
- 看不清或被挡住的，先分清被什么挡住；用同一张板上前后看得清的帧去推，推断的要写明是推断。
- 先描述现象，再说可能的原因；不为了交差凑问题，也不把小问题说大：不影响接触、支撑、遮挡和接近路径的偏差写一句即可。
{source}
## 背景
{context}

## 这些图是什么
{legend}

## 问题
{ask}
{each}
## 图（共 {count} 张）
{images}

## 答案
写到 `{answer}`（JSON，新文件），格式：

    {{"viewer": "你的模型名",
     "answer": "对上面问题的总回答，150 字以内，先说结论",
     "images": [{{"n": 1, "verdict": "ok", "seen": "这张图上实际看到了什么（具体到帧和部位）", "frames": [12, 13]}}, ...],
     "doubts": ["你拿不准、需要提问的对话自己打开看的地方（写图的 n 和帧）"],
     "extra_images": ["你另外生成并打开的源帧图的绝对路径"]}}

- `images` 每张图一条，n 用上面清单的编号。verdict 只有三种：`ok`（和原图吻合，或没有问题）、`problem`（有问题：
  seen 里写清哪几帧、哪个部位、怎么错）、`unclear`（看不清或无法判断：seen 里写为什么）。frames 是有问题或看不清的帧号（没有就省略）。
- 写完后运行：`{check}`
  它会指出缺了哪张图、哪个字段不对；改到它通过为止。
- 最后只回复三行以内：答案文件的路径，和一句话结论。不要把答案内容再贴一遍。
"""

SOURCE = """- 看板上通常已经带着原图。只有当某张图的结论取决于板上看不清的东西时，才自己取原视频的帧来对照（只读操作），
  整个任务最多 {extra} 次，一次把要看的帧取齐：
  `{run} python -B -m obj_retarget.video_frames export {video} {scratch}/frames --frames 40,41,42 [--crop x0,y0,x1,y1 --scale 2]`
  `{run} python -B -m obj_retarget.video_frames sheets {video} {scratch}/sheets --first 30 --last 60 --every 2`
  打开过的这类图把路径写进答案的 extra_images。次数用完仍看不清的，verdict 写 unclear 并说明缺什么：提问的对话会接着查。
"""


def bound(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=sha256(p))


def size_of(path):
    """(width, height) of a JPEG or PNG from its header, or None."""
    import struct
    with open(path, 'rb') as stream:
        head = stream.read(1 << 16)
    if head[:8] == b'\x89PNG\r\n\x1a\n':
        return struct.unpack('>II', head[16:24])
    if head[:2] == b'\xff\xd8':
        i = 2
        while i + 9 < len(head):
            if head[i] != 0xFF:
                i += 1
                continue
            marker = head[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack('>HH', head[i + 5:i + 9])
                return width, height
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            i += 2 + struct.unpack('>H', head[i + 2:i + 4])[0]
    return None


def tokens(path):
    """About what one image adds to the context of whoever opens it."""
    size = size_of(path)
    if not size:
        return 2600
    width, height = size
    scale = min(1., LONG_EDGE / max(width, height))
    return int(round(width * scale * height * scale * TOKENS_PER_PIXEL))


def session_context(session):
    """What a viewer should know of the clip, from a video_task session's current semantics: the caller's own account
    of the action and each hand's states over time. Empty when the session has none yet."""
    try:
        from ..video_task.session import result
        semantics = result(session, 'semantics')
    except Exception:
        return ''
    lines = []
    if semantics.get('notes'):
        lines.append('提问的对话对整段视频的描述（它自己看原视频写的；是待核对的判断，不是事实）：' + str(semantics['notes']).strip())
    for group, label in (('hands', '手'), ('feet', '脚')):
        for side in ('left', 'right'):
            rows = (semantics.get(group) or {}).get(side) or []
            if rows:
                lines.append(f"{'左' if side == 'left' else '右'}{label}：" + '；'.join(
                    f"{r['start']}–{r['end']} {r['state']}" + (f"（{r['basis']}）" if r.get('basis') not in (None, 'observed') else '')
                    for r in rows))
    return '\n'.join('- ' + line for line in lines)


def findings_context(source, paths):
    """The findings a set of boards was drawn for, as a viewer needs them: per board its findings (id, tier, frames,
    worst value), and what each kind of check means once (its route). source: a JSON file with a list "findings"
    (an audit), or a step's packet.json (its humanfit.findings). Only the findings whose board is among paths."""
    value = read(source)
    rows = value.get('findings') if isinstance(value.get('findings'), list) else (value.get('humanfit') or {}).get('findings') or []
    names = {str(Path(p).resolve()): Path(p).name for p in paths}
    by_board, routes = {}, {}
    for f in rows:
        board = str(Path(f['board']).resolve()) if f.get('board') else None
        if board not in names:
            continue
        check = f.get('check', f.get('kind', '?'))
        span = f.get('interval', f.get('span'))
        where = f"f{span[0]}–{span[-1]}" if span else ''
        if f.get('intervals') and len(f['intervals']) > 1:
            where += f"（共 {len(f['intervals'])} 段）"
        worst = f" worst {f['worst']:g}" if isinstance(f.get('worst'), (int, float)) else ''
        by_board.setdefault(board, []).append(f"`{f.get('id')}`（{f.get('tier', '?')}，{where}{worst}）")
        if f.get('route') and check not in routes:
            routes[check] = str(f['route']).split(';')[0].strip()[:160]
    if not by_board:
        return ''
    lines = ['这些板是为下面的体检 finding 画的（finding 只是提示：是不是真问题由图决定）：']
    lines += [f"- {names[b]}：" + '；'.join(items) for b, items in by_board.items()]
    lines.append('各类检查在查什么：' + '；'.join(f"{k}: {v}" for k, v in routes.items()))
    return '\n'.join(lines)


def collect(images=(), globs=(), packet=None, match=None):
    """The image paths of a look, in the order given: explicit paths, glob patterns, and the boards of a step's
    packet.json (optionally only those whose path contains match)."""
    import glob as globbing
    paths = [str(p) for p in images]
    for pattern in globs:
        paths += sorted(globbing.glob(pattern))
    if packet:
        rows = read(packet).get('boards', [])
        paths += [r['path'] if isinstance(r, dict) else r for r in rows]
    if match:
        paths = [p for p in paths if any(m in p for m in match)]
    out, seen = [], set()
    for p in paths:
        q = Path(p).resolve()
        if str(q) in seen:
            continue
        if not q.is_file():
            raise ValueError(f'Not a file: {p}')
        if q.suffix.lower() not in IMAGE:
            raise ValueError(f'Not an image a viewer can open ({", ".join(sorted(IMAGE))}): {p}; split a video into '
                             'sheets first (video_frames sheets)')
        seen.add(str(q))
        out.append(q)
    return out


def split(rows, per, per_tokens):
    """The images in order, cut into one part per viewer: at most per images and about per_tokens tokens each; a remnant
    of a few images joins the part before it rather than starting a viewer of its own."""
    parts, part, held = [], [], 0
    for r in rows:
        if part and (len(part) >= per or held + r['tokens'] > per_tokens):
            parts.append(part)
            part, held = [], 0
        part.append(r)
        held += r['tokens']
    if part:
        parts.append(part)
    if len(parts) > 1 and len(parts[-1]) < max(2, len(parts[-2]) // 4):
        parts[-2:] = [parts[-2] + parts[-1]]
    return parts


def new(look, ask, images, context='', legend='', kinds=(), each='', session=None, video=None, run=None, per=PER_VIEWER,
        findings=None, per_tokens=PER_VIEWER_TOKENS, extra=EXTRA):
    """Write a look folder: look.json and one task per viewer. Returns what the caller needs to start the viewers."""
    look = Path(look).resolve()
    if (look / 'look.json').exists():
        raise FileExistsError(f'{look} is already a look; choose a new folder (a look is not edited)')
    if not str(ask).strip():
        raise ValueError('A look needs a question (--ask): what should the viewer check, and what would be wrong')
    if not images:
        raise ValueError('A look needs images')
    unknown = [k for k in kinds if k not in LEGENDS]
    if unknown:
        raise ValueError(f'Unknown kind {unknown}; one of {sorted(LEGENDS)}, or describe the images with --legend')
    look.mkdir(parents=True, exist_ok=True)
    rows = [dict(n=i + 1, **bound(p), tokens=tokens(p), long_edge=max(size_of(p) or (0, 0))) for i, p in enumerate(images)]
    shared = [x for x in (session_context(session) if session else '', str(context).strip()) if x]
    described = '\n'.join(['- ' + LEGENDS[k] for k in kinds] + ([str(legend).strip()] if str(legend).strip() else [])) or \
        '（没有说明：按图上自带的标题和标注读。）'
    if session and not video:
        try:
            item = read(Path(session) / 'input.json')['video']
            video = item['path'] if isinstance(item, dict) else item
        except Exception:
            video = None
    if session and not run and (Path(session).resolve().parent / 'run.sh').is_file():
        run = str(Path(session).resolve().parent / 'run.sh')
    parts = split(rows, max(1, int(per)), max(1, int(per_tokens)))
    module = 'python -B -m obj_retarget.look check'
    tasks = []
    for k, part in enumerate(parts, 1):
        suffix = '' if len(parts) == 1 else f'_{k}'
        answer = look / f'answer{suffix}.json'
        task = look / f'TASK{suffix}.md'
        check = f"{run + ' ' if run else ''}{module} {look} --part {answer.name}"
        source = SOURCE.format(run=run or '', video=video, scratch=look / f'scratch{suffix}', extra=int(extra)).replace('` python', '`python') \
            if video and int(extra) > 0 else ''
        background = '\n'.join(shared + ([findings_context(findings, [r['path'] for r in part])] if findings else [])).strip()
        task.write_text(TASK.format(
            source=source, context=background or '（提问的对话没有给背景。）', legend=described, ask=str(ask).strip(),
            each=('\n对每张图都要回答：' + str(each).strip() + '\n') if str(each).strip() else '',
            count=len(part), images='\n'.join(f"{r['n']}. `{r['path']}`" + (' *' if r['long_edge'] > LONG_EDGE else '') for r in part),
            answer=answer, check=check, edge=LONG_EDGE))
        tasks.append(dict(task=str(task), answer=str(answer), images=[r['n'] for r in part],
                          tokens=sum(r['tokens'] for r in part)))
    write(look / 'look.json', dict(schema=SCHEMA, created=time.time(), ask=str(ask).strip(), each=str(each).strip(),
                                   kinds=list(kinds), session=str(Path(session).resolve()) if session else None,
                                   images=rows, tasks=tasks))
    return dict(look=str(look), images=len(rows), image_tokens=sum(r['tokens'] for r in rows), viewers=len(tasks),
                prompts=[f"读取 {t['task']}，严格按其中的要求执行。" for t in tasks],
                next='start one subagent per prompt (all in one message, so they run side by side), then: look check ' + str(look))


def problems(look, answer, part):
    """What is wrong with one viewer's answer file, as a list of sentences (empty: it is complete)."""
    out = []
    try:
        value = read(answer)
    except (OSError, ValueError) as exc:
        return [f'{Path(answer).name}: cannot be read as JSON ({exc})']
    if not isinstance(value, dict):
        return [f'{Path(answer).name}: a JSON object is expected']
    if not str(value.get('answer', '')).strip():
        out.append('"answer" (the overall answer to the question) is missing')
    rows = value.get('images')
    if not isinstance(rows, list):
        return out + ['"images" must be a list with one entry per image']
    given = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get('n'), int):
            out.append(f'an entry of "images" has no integer n: {str(r)[:80]}')
            continue
        if r['n'] in given:
            out.append(f'image {r["n"]} is answered twice')
        given[r['n']] = r
    for n in part:
        r = given.get(n)
        if r is None:
            out.append(f'image {n} has no entry')
            continue
        if r.get('verdict') not in VERDICTS:
            out.append(f'image {n}: verdict must be one of {", ".join(VERDICTS)}')
        seen = str(r.get('seen', '')).strip()
        if len(seen) < (16 if r.get('verdict') in ('problem', 'unclear') else 6):
            out.append(f'image {n}: "seen" must say what the image shows' + (' and what is wrong or why it cannot be judged' if r.get('verdict') != 'ok' else ''))
        if 'frames' in r and not (isinstance(r['frames'], list) and all(isinstance(f, int) for f in r['frames'])):
            out.append(f'image {n}: frames must be a list of integers')
    extra = sorted(set(given) - set(part))
    if extra:
        out.append(f'entries for images that are not in this task: {extra}')
    return out


def check(look, part=None):
    """Verify the viewers' answers against the look and bind them (review.json). part: one answer file's name, for the
    viewer's own check of its part (nothing is bound). Returns the review, or raises with what is missing."""
    look = Path(look).resolve()
    manifest = read(look / 'look.json')
    tasks = [t for t in manifest['tasks'] if part is None or Path(t['answer']).name == part]
    if not tasks:
        raise ValueError(f'No task of this look writes {part}')
    wrong = []
    for t in tasks:
        if not Path(t['answer']).is_file():
            wrong.append(f"{Path(t['answer']).name}: not written yet (its viewer: {t['task']})")
            continue
        wrong += [f"{Path(t['answer']).name}: {p}" for p in problems(look, t['answer'], t['images'])]
    if wrong:
        raise ValueError('The look is not answered: ' + '; '.join(wrong))
    if part is not None:
        return dict(ok=True, answer=tasks[0]['answer'])
    changed = [r['path'] for r in manifest['images'] if not Path(r['path']).is_file() or sha256(r['path']) != r['sha256']]
    if changed:
        raise ValueError('Images changed after the look was made (make a new look): ' + ', '.join(changed))
    by_n = {r['n']: r for r in manifest['images']}
    verdicts, answers, doubts, extra, viewers = [], [], [], [], []
    for t in tasks:
        value = read(t['answer'])
        answers.append(str(value['answer']).strip())
        doubts += [str(d) for d in value.get('doubts') or []]
        viewers.append(str(value.get('viewer') or 'viewer'))
        for p in value.get('extra_images') or []:
            if isinstance(p, str) and Path(p).is_file():
                extra.append(bound(p))
        for r in value['images']:
            verdicts.append(dict(n=r['n'], path=by_n[r['n']]['path'], verdict=r['verdict'], seen=str(r['seen']).strip(),
                                 **({'frames': r['frames']} if r.get('frames') else {})))
    verdicts.sort(key=lambda r: r['n'])
    count = {v: sum(r['verdict'] == v for r in verdicts) for v in VERDICTS}
    review = dict(schema=REVIEW, look=bound(look / 'look.json'), ask=manifest['ask'],
                  answers=[bound(t['answer']) for t in tasks], viewers=sorted(set(viewers)),
                  actually_viewed=True, reviewer='viewer subagent (' + ', '.join(sorted(set(viewers))) + '), look ' + look.name,
                  notes=' / '.join(answers), counts=count, verdicts=verdicts, doubts=doubts,
                  images=[dict(path=r['path'], sha256=r['sha256']) for r in manifest['images']] + extra)
    write(look / 'review.json', review)
    return review


def brief(review, everything=False):
    """What check prints: the counts, the overall answer, and every image that is not ok (all of them on request)."""
    lines = [f"look {Path(review['look']['path']).parent.name}: {len(review['verdicts'])} images: " +
             ', '.join(f"{n} {v}" for v, n in review['counts'].items()) + f"; review: {Path(review['look']['path']).parent / 'review.json'}",
             'answer: ' + review['notes']]
    for r in review['verdicts']:
        if everything or r['verdict'] != 'ok':
            frames = (' f' + ','.join(map(str, r['frames']))) if r.get('frames') else ''
            lines.append(f"  {r['n']:>3} {r['verdict']:8s}{Path(r['path']).name}{frames}: {r['seen']}")
    if review['doubts']:
        lines.append('doubts: ' + ' | '.join(review['doubts']))
    return '\n'.join(lines)


def review_of(look):
    """The bound review of a look, for a record that names it: verified again (answers and images unchanged)."""
    look = Path(look).resolve()
    path = look / 'review.json' if look.is_dir() else look
    if not path.is_file():
        raise ValueError(f'{look} has no review.json: run look check first')
    review = read(path)
    if review.get('schema') != REVIEW:
        raise ValueError(f'{path} is not a look review')
    for item in [review['look']] + review['answers'] + review['images']:
        if not Path(item['path']).is_file() or sha256(item['path']) != item['sha256']:
            raise ValueError('The look no longer matches its files (make a new look): ' + item['path'])
    return dict(review, review=bound(path))


def named(record):
    """The reviews of the looks a record names ("look": a look folder, its review.json, or a list of them), verified;
    None when the record names none (or carries them already as bound references)."""
    names = record.get('look') if isinstance(record, dict) else None
    names = [names] if isinstance(names, str) else names
    if not names or not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        return None
    return [review_of(x) for x in names]


def expand(value):
    """Wherever a review names a look, fill in what the look bound: the images (added to those the reviewer lists as
    opened itself), who looked, and the viewer's answer as the notes when the reviewer wrote none. The look stays in
    the record as the bound review.json, so a record says which images its author opened and which a viewer did."""
    if isinstance(value, list):
        return [expand(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: expand(v) for k, v in value.items()}
    reviews = named(out)
    if reviews is None:
        return out
    out['look'] = [r['review'] for r in reviews]
    out.setdefault('actually_viewed', True)
    who = '; '.join(r['reviewer'] for r in reviews)
    out['reviewer'] = (str(out['reviewer']).strip() + ' with ' + who) if str(out.get('reviewer') or '').strip() else who
    if not str(out.get('notes') or '').strip():
        out['notes'] = ' / '.join(r['notes'] for r in reviews)
    own = list(out.get('images') or [])
    have = {(x['path'] if isinstance(x, dict) else str(Path(x).resolve())) for x in own}
    for r in reviews:
        for item in r['images']:
            if item['path'] not in have:
                have.add(item['path'])
                own.append(dict(item))
    out['images'] = own
    return out


def answer_with_look(record, holder='packet', listing='viewed_images'):
    """The same for an object tool's answer, in place: such an answer names its packet (record[holder], whose members are
    the images to view) and lists the viewed paths (record[listing]). A look named in it counts for every member it
    bound with the member's own hash; the packet's hash is filled in when the answer leaves it out (the look binds
    the very images, which is what that hash guards). Members neither listed nor looked at still fail the tool's check."""
    reviews = named(record)
    if reviews is None:
        return record
    members = read(record[holder])['members']
    looked = {item['path']: item['sha256'] for r in reviews for item in r['images']}
    seen = [m['path'] for m in members if looked.get(str(Path(m['path']).resolve()), looked.get(m['path'])) == m['sha256']]
    record[listing] = sorted(set(record.get(listing) or []) | set(seen))
    record.setdefault(holder + '_sha256', sha256(record[holder]))
    record['actually_viewed'] = True
    who = '; '.join(r['reviewer'] for r in reviews)
    record['reviewer'] = (str(record['reviewer']).strip() + ' with ' + who) if str(record.get('reviewer') or '').strip() else who
    record['look'] = [r['review'] for r in reviews]
    return record

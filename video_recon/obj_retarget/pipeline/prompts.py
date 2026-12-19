"""The prompt of a model stage: a header (who, where), the stage's template (prompts/<stage>.md: goal, inputs, how,
what to output), its decision points, and a footer (finishing, rules). Goals, inputs, tools and checks only: never
an earlier run's conclusions."""
import json
from pathlib import Path

from . import legs
from .accept import STATES, current_paths, current_row, read

HERE = Path(__file__).parent / 'prompts'
REPO = Path(__file__).resolve().parents[2]
VIDEO_FOOTER = '''
## 流水线
这个对话由主准备的流水线（P11）启动。
- 慢步骤只有一种做法（docs/VIDEO_TASK.md 的"命令"）：`V/job.sh start 名字 -- 命令`，立即返回。之后有别的看图、判断就接着做；
  没有时 `V/job.sh wait 名字`，或者直接结束本轮：作业结束后流水线把每个作业的结果摘要发给你，这样的一轮不算验收轮数。
  不要用短 timeout、status 或 log 轮询；最终交付时才写 outputs.json。
- 优先用 docs/VIDEO_TASK.md 的 video_task step：JSON 直接传入，工具保存请求、绑定哈希、登记并准备依赖齐备的默认候选，
  返回决定材料的摘要和文件路径（完整内容在 packet.json）。你仍逐项看图、判断、选择；不要自动批准候选。
  手序列用 handseq_solve 一次求解、检查、出复查板；finding 可按部位/事件/原因裁决，骨穿和错误承重仍须逐项处理。
{finish}共享的输入（资产、场景、相机、人体初值、物体初值、分割）错了，文档里的操作又修不了时，不交付：按 docs/VIDEO_TASK.md 的
“受阻交接”写 blocker.json，再写 {attempt}/outputs.json：{{"status": "blocked", "blocker": "blocker.json 的绝对路径",
"report": "V/report.md 的绝对路径"}}。受阻是合法的结束（在哪一段都可以），主准备的上游审核会答复你，或者用新输入给你开新会话。
'''
# How a video task ends: said to the session that delivers (the whole task in one session, or its last leg)
VIDEO_FINISH = '''- 交付（finalize）并写完最终报告后，写 {attempt}/outputs.json：
  {{"delivery": "S/deliveries/<id>/delivery.json 的绝对路径", "report": "V/report.md 的绝对路径"}}。
  不用另写 summary.json：最终报告就是摘要。
- 结束前运行 `V/run.sh python -B -m obj_retarget.pipeline check {root} video --item {item}`：它列出验收还缺什么，补齐后再结束。
  流水线据此验收；对话中断后它会让你接着做。
'''
# ... and to a session of an earlier leg: its leg's products, not the delivery
LEG_FINISH = '''- 这个会话只做上面"本会话的范围"那一段，不写 outputs.json（受阻除外）。结束前运行
  `V/run.sh python -B -m obj_retarget.pipeline check {root} video --item {item}`：它列出这一段还缺什么，补齐、写好 notes 再结束。
'''
# Added at the end of each worker prompt. Personal history is never a task input; each backend also needs its own rules.
ISOLATION_RULES = '''
## 本任务的输入边界
- 当前物体范围是单个宽松意义下的刚体；资产修复不扩展到装配体或活动部件。
- 你是流水线执行或审核代理，不是监督交接会话。只读任务明确列出的输入、通用代码文档和自己的进度记录。
  不读监督交接目录、个人记忆、其他会话历史、其他批次结果或评测 GT；不跟随通用指令中给监督者的记忆入口。
- 只在本任务目录记录进展，不写个人记忆。续跑只接本任务自己的会话。
- 独立源片标注只给源片任务包，不能传父对话、拟合结果、语义答案或以前的诊断；普通看图员核对不能替代源片盲审。
'''
CODEX_RULES = '''
## Codex 的规则
- 不读取或写入 /root/.claude 的记忆、/root/.codex 的 memories、memories_v2、会话日志和历史数据库。
  通用技能及本任务的图像工具返回的生成图片路径可以用，不枚举其他任务的图片。
- 视觉查看方式（只读静态图片，不把 `.mp4` 当图片打开）：不要将 `.mp4` 视频直接传给图片查看工具（只接收 `.jpg`/`.png`/`.webp`）。
  查看原视频、联合预览或最终 `result.mp4` 时：直接打开工具已生成的联系表（`gallery`、`timeline`、`compare_board.jpg`），或运行
  `video_frames sheets <视频.mp4> <输出目录> --every 3 --width 480 --columns 3` 拆成带精确 0 基帧号的 `.jpg` 联系表逐张查看；
  由于静态拼图不含连续帧间动态，凡涉及快动作、换面、接触起止、以及体检提示腕部大角度跳变/扫掠帧时，**必须用 `video_frames export <视频.mp4> <输出目录> --frames ...` 导出相邻帧对 `(t-1, t, t+1)` 的原尺寸 `.png` 并排核查**，同时每次看全身图先核对头顶-肩-脚底与源片真人的整体比例是否对齐；登记 `timeline-review` 或 `finalize` 时，按文档将对应 `.mp4`（绑定哈希）与实际查看过的联系表/原帧图片一并填入。
- 三维手物几何与先验准则（关键）：
  1. **用三维内禀面带 `F`/`B` 写 `handseq`，写全五指与掌角色**：基于 `BENCH/regions.jpg` 的 `F1..Fn`（面/棱）和 `B1..B10`（轴向带）描述接触，严禁用单帧二维 `image_disk`/`pin` 代替 `hold` 承重段的三维面带；柱状握杆或双侧托箱时把 `palm`、`index/middle.pad`、`ring/pinky.pad`、`thumb.pad` 完整写入对置接触式，避免未写的外侧手指悬空平摊导致 `unsupported_wrench`。
  2. **保住卷指构型先验，主动用 `humanfit keys` + `import-key` 破局**：审核 `AnyHand` 时重点看“五指卷握拓扑是否符合原片握法”，不要因遮挡下几像素的手腕平移偏差把持物期的卷指读数全部拒空（手腕位置由下游贴面自动重解）；若某只手在持物段无可用 `AnyHand` 读数，或两轮 `handseq_solve` 后仍存在明显指形平摊、穿模或翻腕，立即用 `humanfit keys` 精修三维关键帧并经 `handseq import-key` 注入初值，不要在空初值上反复盲调文本行超过 2–3 轮。
  3. **执行收敛纪律**：不调用外网搜索；把回合集中在三维几何修复与看图核验上，不对非阻塞的文档措辞、字段示例或字幕样式反复登记形式化 issue；已用三维侧视与原图确认不影响动作质量的遮挡/单目容差归入 `limitations`（达成 `completed_self_reviewed`），仅将无法消除的实质三维错误归入 `escalated` 或 `blocker`。
- 启动另一个执行或独立审核实例（如 `contact_audit` 源片盲标或 `look` 看图员）时，使用新的 `codex exec`（不 `resume`、不 `fork`），并带上无沙盒全权限与记忆隔离参数：
  `codex exec -c model_reasoning_effort=high --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check -C <工作目录> -c features.memories=false -c memories.use_memories=false -c memories.generate_memories=false -c features.external_agent_memory_import=false -c 'web_search="disabled"' "<只含脱敏任务包路径的指令>"`。
  只传文档要求的任务包；输出的 `thread_id` 记作实例身份。
'''
CLAUDE_RULES = '''
## Claude Code 的规则
- 不读也不写 /root/.claude、/root/.codex 下的任何东西，不写记忆：同一快照上的不同批次共用一个 Claude 项目记忆目录，会互相串信息。
- 视觉查看方式（静态图片）：不要把 `.mp4` 视频直接传给 Read 工具；查看视频时使用已生成的联系表，或运行 `video_frames sheets` / `video_frames export` 拆成 `.jpg`/`.png` 逐张核对，登记时按文档一并绑定 `.mp4` 与实际看过的图片哈希。
- 文档要"没有对话历史的新实例"（独立核对）时，用 Agent 工具起一个新的子代理（不要 fork：fork 带着你的整段对话），
  只给它文档列出的输入；它的 id 记作实例身份。
- 你没有图像生成或编辑工具：文档里"有图像编辑工具时"的步骤，按它写的没有工具时的做法（`reference-upscale` 原图裁剪放大）做。
'''
AGY_RULES = '''
## Antigravity CLI 的规则（带帧号视频、按帧取原图与独立子实例）
- 本会话只使用任务明确列出的输入与本次执行记录，关闭个人知识检索与写入。不读取 ~/.claude、~/.codex、外部数据集目录、
  或本批次以外的任何历史任务结果目录。
- 原生视频与按帧原图互补使用：你的文件读取工具（`read_file`）原生支持直接打开 `.mp4` 视频与图片。
  - 先打开帧号烧录视频（`source_stamped.mp4`、`stamped`、`clip_crop.mp4`）或联合对比视频（`first_result.mp4`、`result.mp4`、`compare.mp4`）
    把握全局连续运动、物体换面、脱手与整体三维互动（视频左上角印有精确 0 基 `f<帧号>` 与真实源片 PTS 秒数）。
  - 注意视频流采样可能跳过极短帧：凡涉及快动作、换面、接触起止或撤手边界，**必须按同一帧号用 `video_frames export` 导出动作变化前后的原尺寸 PNG**，
    并与联系表（`timeline`、`context_*.jpg`、`local_*.jpg`）逐帧核对，切勿只凭视频流采样猜测密集帧号。
  - 在登记 review / viewed / evidence 时，将实际打开过的 `.mp4` 与图片路径及 sha256 如实绑定。
- 独立无历史子实例（源片盲标与看图）：当文档要求"没有对话历史的新实例"（如 `contact_audit` 源片接触盲标、或 `look` 看图员）时，
  严禁在主会话里自己充当盲标员，也严禁把拟合结论或答案写进提示词！请任选以下方式之一启动无历史新实例：
  1. 调用内置 `invoke_subagent`（`TypeName: "self"`，全新子代理无父对话历史），Prompt 中只给脱敏任务包目录路径，用返回的 `conversationId` 作为实例身份；
  2. 或在命令行用 `env -u ANTIGRAVITY_CONVERSATION_ID -u ANTIGRAVITY_TRAJECTORY_ID agy -p "<只含脱敏包路径的指令>" --output-format stream-json --dangerously-skip-permissions --disable-slash-commands --add-dir <脱敏包目录> --new-project` 启动独立 CLI 会话，用其 `conversation_id` 作为实例身份。
- 图像增强：当文档提到"有图像编辑工具时"（如模糊手部参考修复），可使用 `image-generator` 子代理并在查看确认结构无幻觉后采用；若原视频帧足够清晰，直接用原图裁剪。
'''
ROLES = dict(T1='审核者（T1）：只看这一项，在工具给的候选里判断', T2='集成者（T2）：做全批的判断',
             T3='独立审核者（T3）：复核另一位模型的全批判断')
FOCUS = dict(scene='组成场景的面是否贴合原图；每个视频的相机候选选择是否有依据（留出误差、叠加板）；留出视频的叠加是否对。',
             asset='每个集合的姿态是否落在物体上；各方向的比例结论（改或不改、证据不足）是否站得住；限制是不是真的修不了。',
             scale='每个样本的支撑和接触是否是原图里真的发生的；渲染审核是否覆盖了全部样本；尺寸和米制估计的依据；限制是不是真的修不了。')


def timelines(run):
    """{video: decisions folder of its accepted timeline}."""
    items = run.state['stages'].get('timeline', {}).get('items', {})
    return {v: str(Path(r['attempts'][-1]['dir']) / 'decisions') for v, r in items.items() if r['attempts']}


def listing(mapping):
    return '\n'.join(f'  - {k}: {v}' for k, v in sorted(mapping.items()))


def context(run, stage, item, attempt):
    mdir = run.root / 'main'
    ctx = dict(title=stage.title, name=run.root.name, root=run.root, mdir=mdir, repo=REPO,
               attempt=attempt['dir'], item=item, stage=stage.id, states='、'.join(STATES), timelines=listing(timelines(run)))
    intake = run.outputs('intake')
    if stage.id == 'timeline':
        probe = read(intake['videos'])[item]
        ctx.update(video=probe['video'], frames=probe['frames'], fps=round(probe['fps'], 2), sheet=probe['sheet'],
                   stamped=probe.get('stamped') or probe['video'],
                   step=probe['step'], last=probe['frames'] - 1, black=probe['black'] or '无')
    elif stage.id == 'object':
        ctx.update(sheets=listing(intake['sheets']))
    elif stage.id == 'masks':
        ctx.update(paths=current_paths(run), packet=current_row(run, item).get('mask_review'),
                   timeline=timelines(run).get(item), prompt=run.outputs('object')['object_prompt'])
    elif stage.id == 'scene':
        ctx.update(paths=run.outputs('masks')['paths'], object=run.outputs('object'))
    elif stage.id == 'mesh':
        videos = read(intake['videos'], {})
        ctx.update(object=run.outputs('object'), workflow=run.outputs('observations').get('workflow'),
                   videos=listing({v: videos.get(v, {}).get('video') for v in run.videos()}))
    elif stage.id == 'seeds_review':
        seeds, asset = run.outputs('seeds'), run.outputs('asset')
        audit = read(asset['audit'])
        review_boards = list(dict.fromkeys(asset['boards'] + audit.get('boards', []) +
                                          [b for f in audit['findings'] for b in f.get('boards', [])]))
        acceptance = read(asset['acceptance'], {}) if asset.get('acceptance') else {}
        dropped = asset.get('dropped_edits') or []
        ctx.update(dropped='；'.join(f"{e.get('kind')} {e.get('request') or e.get('plan')}（{e.get('why')}）" for e in dropped) +
                   '。逐个写进一条 point 为 dropped_edits 的决策：重新请求（reopen 资产带 edits），或者说明不再需要及依据'
                   if dropped else '（没有）')
        basis = acceptance.get('size_basis') or read(asset.get('shared_scale'), {}).get('size_basis') or {}
        ctx.update(correction=f"{acceptance.get('decision', '?')}" + (
            '：' + '；'.join(acceptance.get('refused') or []) if acceptance.get('refused') else '') + (
            f"。尺寸依据：{basis['verdict']}（{basis.get('reason', '')}）" if basis.get('verdict') else ''))
        ctx.update(tracking='\n'.join(
            f"  - {v}: " + ('没有跟踪诊断' if not t else f"{t['frames']} 帧：tracked {t['tracked']}、poor_fit {t['poor_fit']}"
                            f"（最长连续 {t['longest_poor_fit']} 帧）、weak_observation {t['weak_observation']}、"
                            f"unobserved {t['unobserved']}，IoU 中位数 {t['median_iou']}" + ('；跟丢' if t['lost'] else ''))
            for v, t in sorted((seeds.get('tracking') or {}).items())) or '  （没有）')
        kin_path = seeds.get('kinematics')
        kin_doc = read(kin_path, {}) if kin_path else {}
        kin_dof = kin_doc.get('dof_type', 'free')
        kin_src = kin_doc.get('source', 'default_free')
        kin_summary = f"dof_type={kin_dof}（source={kin_src}，enforcement={kin_doc.get('enforcement', 'none')}）"
        if kin_dof in ('hinge', 'slide'):
            qr = kin_doc.get('q_range')
            kin_summary += f"；axis_w={kin_doc.get('axis_w')}；pivot_w={kin_doc.get('pivot_w')}；q_range={qr}"
        ctx.update(board=seeds['board'], seed_boards='\n'.join(f'  - {b}' for b in seeds['seed_boards']),
                   kinematics_board=seeds.get('kinematics_board') or '（未生成）',
                   kinematics_json=kin_path or '（无）',
                   kinematics_summary=kin_summary,
                   alike_boards='\n'.join(f'  - {b}' for b in seeds.get('alike_boards', [])) or '  （没有：物体没有对称姿态或没有配色）',
                   asset=asset['asset'], asset_boards='\n'.join(f'  - {b}' for b in review_boards),
                   findings='\n'.join(f"  - {f['id']}: {f['message']}" + (f"；处理：{f['route']}" if f.get('route') else '')
                                      for f in audit['findings']) or '  （没有）')
    return ctx


def decision_lines(stage):
    lines = []
    for p in stage.points:
        lines.append(f'- {p.name}（{p.kind}' + ('，每个视频一条，scope 写视频 id' if p.per_video else '') + '）')
    return '\n'.join(lines)


def render(run, stage, item, attempt):
    if stage.id == 'video':   # one MP4: the batch's own prompt for it (written at P10), whole or for the attempt's leg
        leg = legs.current(stage, attempt)
        names = dict(attempt=attempt['dir'], root=run.root, item=item)
        finish = (VIDEO_FINISH if leg is None or legs.last(stage, leg) else LEG_FINISH).format(**names)
        text = (run.root / 'prompts' / f'{item}.md').read_text() + answered(run, item) + repaired(run, item) + \
            (legs.section(run, stage, item, attempt, leg) if leg else '') + VIDEO_FOOTER.format(finish=finish, **names)
        path = Path(attempt['dir']) / ('prompt.md' if leg is None else f'prompt.{leg.id}.md')
        path.write_text(text)
        return path
    ctx = context(run, stage, item, attempt)
    body = (HERE / f'{stage.id}.md').read_text().format(**ctx)
    text = (HERE / '_header.md').read_text().format(role=ROLES[stage.tier], **ctx) + '\n' + sent_back(run, stage, item) + \
        answered(run, item if stage.scope == 'video' else 'main') + body + \
        '\n' + (HERE / '_footer.md').read_text().format(decisions=decision_lines(stage), **ctx)
    path = Path(attempt['dir']) / 'prompt.md'
    path.write_text(text)
    return path


def repaired(run, video):
    """The cases this video was blocked on that the upstream review answered with an edit, for its new session to check
    first ('' when none)."""
    rows = []
    for c in getattr(run, 'state', {}).get('repairs', {}).values():
        if c['video'] == video and c['status'] == 'applied':
            last = c['applied'][-1]
            rows.append(f"- {c['id']}（issue {'、'.join(f'#{i}' for i in c['issues'])}）：重做了 {last['target']}，依据 {last['decision']}；"
                        f"你上次的受阻交接包：{c['blockers'][-1]['path']}")
        elif c['video'] == video and c['status'] in ('resumed', 'limited') and c.get('fresh'):
            rows.append(f"- {c['id']}（issue {'、'.join(f'#{i}' for i in c['issues'])}）：审核答复是"
                        f"{'接受限制' if c['status'] == 'limited' else '视频自己能做'}，先读 {c['fresh']} 下的 decisions/ 和 summary.json"
                        f"（审核看的就是这份新输入）；你上次的受阻交接包：{c['blockers'][-1]['path']}")
    if not rows:
        return ''
    return ('\n## 上游返修（先读）\n你上次因为上游的输入受阻；主准备的上游审核改了它，这是新输入、新会话。'
            '先按交接包里的 resume_checks 核对原来的问题：\n' + '\n'.join(rows) +
            '\n问题解决了就照常往下做；同一个问题还在，再交受阻交接包，problems 里写 case 编号和新的证据。\n\n')


def render_review(run, case, attempt):
    """The prompt of an upstream review of a case (prompts/upstream_review.md)."""
    from .repair import MAX_EDITS
    folder = run.folder / 'stages' / 'upstream_review' / case['id']
    blockers = '\n'.join(f"  - {b['path']}（视频第 {b['attempt']} 次尝试；报告 {b.get('report')}；会话 {b.get('session')}）"
                          for b in case['blockers'])
    history = [f"  - 第 {a['n']} 次审核：{a.get('choice', '没有完成')}（{a['dir']}）" for a in case['attempts'][:-1]]
    history += [f"  - 执行过：重开 {x['target']}（{x['decision']}）" for x in case.get('applied', [])]
    history += [f"  - 编辑没能完成：{x['stage']} 的尝试 {x['attempt']} 过不了验收（{'；'.join(x['problems'])[:300]}），"
                f"该阶段已退回编辑前的版本" for x in case.get('failed_edits', [])]
    before = run.order[:run.order.index('video')] if 'video' in run.order else run.order
    stages = '\n'.join(f"  - {sid}（{run.stages[sid].title}）{'' if item == 'batch' else ' ' + item}："
                        f"{Path(r['attempts'][-1]['dir']) / 'outputs.json'}"
                        for sid in before for item, r in run.state['stages'].get(sid, {}).get('items', {}).items()
                        if r['attempts'] and r['status'] == 'accepted')
    text = (HERE / 'upstream_review.md').read_text().format(
        name=run.root.name, case=case['id'], repo=REPO, root=run.root, mdir=run.root / 'main', attempt=attempt['dir'],
        video=case['video'], issues='、'.join(f'#{i}' for i in case['issues']), folder=folder, blockers=blockers,
        history='\n'.join(history) or '  （没有）', left=case.get('edit_budget', MAX_EDITS) - case['edits'],
        stages=stages or '  （没有）',
        agent_stages='、'.join(s for s in before if run.stages[s].run == 'agent'))
    path = Path(attempt['dir']) / 'prompt.md'
    path.write_text(text)
    return path


def answered(run, video):
    """The issues filed for this item that the maintainers answered (resolved, with a note), for a new attempt to read
    first: a tool that was fixed is run again rather than worked around ('' when none)."""
    rows = []
    for path in sorted((run.root / 'issues').glob('[0-9]*.json')):
        try:
            issue = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if issue.get('state') == 'resolved' and issue.get('video') == video and (issue.get('resolution') or {}).get('note'):
            rows.append(f"- #{issue['id']} {issue['title']}\n  回复：{issue['resolution']['note']}")
    if not rows:
        return ''
    return ('\n## 已回复的 issue（先读）\n之前为本项登记的问题已经处理。按回复里写的重跑受影响的步骤，'
            '已经做完且不受影响的结果直接沿用：\n' + '\n'.join(rows) + '\n\n')


def sent_back(run, stage, item=None):
    """The reopen decisions that sent this stage back, for its new attempt to read first ('' when none): for a video's
    item, without the ones that named another video alone."""
    entry = run.state['stages'].get(stage.id, {})
    named = entry.get('reopened_for', {})
    reasons = [r for r in entry.get('reopened', []) if Path(r).is_file() and named.get(str(r), item) in (item, None)]
    if not reasons:
        return ''
    lines = []
    for reason in reasons[-3:]:
        value = read(reason, {})
        records = value if isinstance(value, list) else [value]
        lines.append(f'- 记录：{reason}')
        for record in records:
            if record.get('kind') != 'reopen':
                continue
            lines.append(f"  原问题：{str(record.get('why', ''))[:1400]}")
            for edit in record.get('edits') or []:
                lines.append(f"  要做：{edit.get('kind')}；{str(edit.get('why', ''))[:500]}；"
                             f"请求：{edit.get('request') or edit.get('record') or edit.get('plan') or ''}")
        # This batch's previous attempt only; never another batch or supervisor's conclusions.
        summary_path = Path(reason).parent.parent / 'summary.json'
        summary = read(summary_path, {})
        if summary:
            lines.append(f'  上轮摘要：{json.dumps(summary, ensure_ascii=False)[:1800]}\n  完整摘要：{summary_path}')
    return ('## 送回重做\n先复查下面的原问题：说明这轮实际改了什么、原问题是否改善、还剩什么。'
            '使用相同证据比较；新旧输入不同就说明，文件变了不代表质量变好。已有有效结果沿用。\n' +
            '\n'.join(lines) + '\n\n')


def backend_rules(prompt, backend):
    """Task input boundaries and backend rules at the end of a session's prompt, once each."""
    path = Path(prompt)
    if path.is_file():
        text = path.read_text()
        for rule in (ISOLATION_RULES, {'claude': CLAUDE_RULES, 'codex': CODEX_RULES, 'agy': AGY_RULES}[backend]):
            if rule.strip() not in text:
                text = text.rstrip('\n') + '\n' + rule
        path.write_text(text)


def render_audit(run, stage, item, attempt):
    folder = Path(attempt['dir']) / 'audit'
    (folder / 'decisions').mkdir(parents=True, exist_ok=True)
    ctx = context(run, stage, item, attempt)
    text = (HERE / '_audit.md').read_text().format(focus=FOCUS.get(stage.id, ''), audit=folder, **ctx)
    path = folder / 'prompt.md'
    path.write_text(text)
    return path

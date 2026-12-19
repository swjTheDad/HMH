"""Stages and decision points; the main preparation's stage table (docs/design/STAGED_PIPELINE.md, section 2)."""
from dataclasses import dataclass
import os

# Models for the agent roles: T1 reviews one item, T2 integrates the batch, T3 audits T2's batch judgments, TV owns one
# video from its handoff to its delivery (one MP4, or chained across VIDEO_LEGS). backend: agy (`agy -p`), codex
# (`codex exec`) or claude (`claude -p`); a batch's pipeline.json overrides them per tier ("tiers") and per stage
# ("stage_agents"): agents.model
_CODEX_MODEL = os.environ.get('HMH_SOL_MODEL') or os.environ.get('OBJ_RETARGET_CODEX_MODEL', 'gpt-6.2-sol')
_CODEX_EFFORT = os.environ.get('HMH_SOL_EFFORT') or os.environ.get('OBJ_RETARGET_CODEX_EFFORT', 'max')
_AGY_MODEL = os.environ.get('HMH_NEON_MODEL') or os.environ.get('OBJ_RETARGET_AGY_MODEL', 'gemini-4-neon-high')
_AGY_EFFORT = os.environ.get('HMH_NEON_EFFORT') or os.environ.get('OBJ_RETARGET_AGY_EFFORT', 'high')
CODEX_VIDEO = dict(backend='codex', model=_CODEX_MODEL, effort=_CODEX_EFFORT)
AGY_VIDEO = dict(backend='agy', model=_AGY_MODEL, effort=_AGY_EFFORT)

TIERS = dict(T1=dict(backend='codex', model=_CODEX_MODEL, effort='high'),
             T2=dict(backend='codex', model=_CODEX_MODEL, effort='high'),
             T3=dict(backend='codex', model=_CODEX_MODEL, effort='high'),
             TV=dict(CODEX_VIDEO))
AGY_TIERS = dict(T1=dict(backend='agy', model=_AGY_MODEL, effort='medium'),
                 T2=dict(backend='agy', model=_AGY_MODEL, effort='high'),
                 T3=dict(backend='agy', model=_AGY_MODEL, effort='high'),
                 TV=dict(CODEX_VIDEO))
CLAUDE_TIERS = dict(T1=dict(backend='claude', model='claude-sonnet-4-6', effort='high'),
                    T2=dict(backend='claude', model='claude-opus-4-6', effort='max'),
                    T3=dict(backend='claude', model='claude-opus-4-6', effort='max'),
                    TV=dict(backend='claude', model='claude-opus-4-6', effort='max'))
AGY_STAGE_AGENTS = {
    'video.hands': dict(backend='agy', model=_AGY_MODEL, effort='high'),
    'video.deliver': dict(backend='agy', model=_AGY_MODEL, effort='high'),
}
CONCURRENCY = dict(T1=4, T2=1, T3=1, TV=8)   # TV: about one session per card; their slow steps queue on the card


@dataclass(frozen=True)
class Point:
    """A judgment a stage records: name, kind (choose, approve, annotate, describe, exception, reopen) and
    whether every video needs its own."""
    name: str
    kind: str
    per_video: bool = False


@dataclass(frozen=True)
class Leg:
    """A part of a long model task that runs in a session of its own, with an empty context (legs.py). done: the
    products that show it finished, by name (the video stage: stages of the video's session, or hand_tracks, the
    hand sequence it chose): a leg ends when they exist, whatever else its session did. Its words for the prompt are
    in prompts/<stage>.<id>.md."""
    id: str
    title: str
    done: tuple = ()


@dataclass(frozen=True)
class Stage:
    """scope: batch (one) or video (one per video, in parallel). run: compute (the orchestrator) or agent (a model
    of `tier` with the prompt prompts/<id>.md; the video stage takes the batch's own per-video prompt, BATCH/prompts/<id>.md).
    audit: T3 reviews the accepted result. budget: minutes before the
    stage is flagged (a video stage of model tasks: per wave of its tier's concurrency). may_reopen: earlier stages
    its decisions may send back. summary: a model stage writes a one-page summary.json beside its outputs (not one
    whose outputs name its report). legs: the task as a chain of sessions, in order (legs.py); none: one session.
    compact: the context size (tokens) at which a Claude session of this task has its client summarize the
    conversation and go on from the summary (legs.compact_at; 0: the client's own default, the model's whole window)."""
    id: str
    title: str = ''
    scope: str = 'batch'
    needs: tuple = ()
    run: str = 'compute'
    tier: str = None
    points: tuple = ()
    audit: bool = False
    budget: int = 60
    may_reopen: tuple = ()
    summary: bool = True
    legs: tuple = ()
    compact: int = 0


# One video's task, cut where its work changes kind and what one part leaves behind is on disk for the next: each leg
# re-reads only its own images and tool results, not the whole video's (a single session re-read about 450K tokens on
# each of its 700 requests). A later leg still fixes an earlier product with the same tools when it finds it wrong.
VIDEO_LEGS = (
    Leg('understand', '看懂视频：语义、人体基线、双手证据', done=('semantics', 'baseline', 'active', 'references', 'anyhand')),
    Leg('object', '物体轨迹', done=('object',)),
    Leg('hands', '双手序列', done=('hand_tracks',)),
    Leg('body', '全身人体', done=('humanfit',)),
    Leg('deliver', '结果视频、独立接触核对、交付', done=('render', 'delivery')),
)

MAIN_PREP = (
    Stage('intake', 'P0 接收', budget=10),
    # the models that do not read the object's name start as soon as the videos are known, beside the timeline's and
    # the object's model tasks: perception then finds their results in the model cache and runs the segmentation alone
    Stage('models', 'P0.5 不读提示词的模型（人体、深度）', needs=('intake',), budget=60),
    Stage('timeline', 'P1 全片理解', scope='video', needs=('intake',), run='agent', tier='T1', budget=20,
          points=(Point('timeline', 'describe'),)),
    Stage('object', 'P1 汇总：物体和面', needs=('timeline',), run='agent', tier='T2', budget=20,
          points=(Point('object', 'choose'), Point('surfaces', 'describe'))),
    Stage('perception', 'P2 感知', needs=('object', 'models'), budget=60),
    Stage('masks', 'P3 分割审核', scope='video', needs=('perception',), run='agent', tier='T1', budget=20,
          points=(Point('mask', 'choose'),), may_reopen=('timeline',)),
    Stage('scene', 'P4+P5 场景和相机配准', needs=('masks',), run='agent', tier='T2', audit=True, budget=90,
          points=(Point('views', 'choose'), Point('surfaces', 'choose'), Point('camera', 'choose', per_video=True),
                  Point('scene', 'approve')), may_reopen=('masks',)),
    Stage('observations', 'P6 观测和人体', needs=('scene', 'timeline'), budget=60),
    Stage('mesh', 'P6.5 新物体的网格', needs=('observations',), run='agent', tier='T2', budget=180,
          points=(Point('views', 'choose'), Point('mesh', 'approve'))),          # skipped when init gave a mesh
    Stage('asset', 'P7 物体资产和统一尺寸', needs=('mesh',), budget=30),
    Stage('seeds', 'P9 初值和交接', needs=('asset',), budget=60),
    Stage('seeds_review', 'P9 全批初值和资产检查', needs=('seeds',), run='agent', tier='T2', budget=30,
          points=(Point('seeds', 'approve'),), may_reopen=('scene', 'mesh', 'asset', 'seeds')),
    Stage('delivery', 'P10 交付', needs=('seeds_review',), budget=10),
    Stage('video', 'P11 单视频：物体轨迹和全身人体', scope='video', needs=('delivery',), run='agent', tier='TV', budget=240,
          summary=False,                    # its outputs.json names the video's report.md: no second summary to write
          legs=VIDEO_LEGS, compact=400_000),
)


def table(stages=MAIN_PREP):
    """{id: stage}, checked: unique ids, known needs and reopen targets that come earlier."""
    out = {}
    for s in stages:
        if s.id in out or not set(s.needs) <= set(out) or not set(s.may_reopen) <= set(out):
            raise ValueError(f'stage {s.id}: duplicate, or needs/reopens a stage not before it')
        if (s.run == 'agent') != (s.tier in TIERS) or s.scope not in ('batch', 'video'):
            raise ValueError(f'stage {s.id}: agent stages name a tier; scope is batch or video')
        if s.legs and (s.run != 'agent' or len({g.id for g in s.legs}) != len(s.legs)):
            raise ValueError(f'stage {s.id}: legs belong to a model stage and have unique ids')
        out[s.id] = s
    return out


def descendants(stage_id, stages=MAIN_PREP):
    """The stage and every stage that needs it, directly or not, in table order."""
    found = {stage_id}
    for s in stages:
        if set(s.needs) & found:
            found.add(s.id)
    return [s.id for s in stages if s.id in found]

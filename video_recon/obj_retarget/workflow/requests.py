"""Main-conversation work requests. No visual acceptance by the tools."""
from pathlib import Path


def main_request(stage, spec):
    ep=spec["episode"];deps=spec["dependencies"]
    common=dict(stage=stage,episode_id=ep["episode_id"],video=ep["video"],
                response_command=f"provide --episode {ep['episode_id']} --stage {stage} --record RESPONSE.json",
                actor="main_conversation",requires_user_approval=False)
    descriptions={
        "source_overview":"Sample a few source frames to understand the task and identify the target object. Record only the sample ranges actually viewed and a short task_summary. Do not perform a full-frame source review or record foot/body support or full contact timelines here: the per-video conversation does that in its semantics stage.",
        "mask_review":"Briefly inspect the sampled object overlays (every ~10 frames plus relevant changes), focusing on whether unrelated objects were included. Preserve the target's own components. Record only sampled frames actually viewed; no required full-frame mask audit. Correct confirmed extra instances using retained masks. Empty person/object masks during absence or occlusion are allowed; do not add person-presence reviews, annotation requests or model reruns merely because masks are empty. Numerical structure checks run in code.",
        "asset":"The asset stage takes the published asset at its shared size. Fit the asset on this workflow's observations (asset_fit), fit and review its shared size (asset_fit scale-request, shared_object_scale, asset_fit share), then run: workflow --root ROOT set-scale --scale SHARED_SCALE.json, and prepare again (docs/MAIN_PREP.md).",
    }
    return dict(common,instruction=descriptions[stage],inputs=deps,
                result_schema=f"See docs/MAIN_PREP.md#{stage}")

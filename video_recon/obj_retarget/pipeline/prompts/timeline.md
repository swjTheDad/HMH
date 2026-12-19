## 目标
看懂视频 {item} 里发生了什么，写成时间线。后面的阶段从时间线里找证据：物体在哪里静止、什么时候被拿起、
什么时候一端着地或贴着某个面、露出了哪些面、哪段模糊或被挡。

## 输入
- 原视频：{video}（{frames} 帧，{fps} fps；黑帧：{black}）
- 全片帧号烧录视频（左上角印有精确 `f<帧号>` 与真实源片 PTS 秒数，原生支持视频的模型可直接打开一次看完）：{stamped}
- 全片缩略图板：{sheet}（每隔 {step} 帧一格，帧号写在格子上方）
- 需要看清局部快动作、换面或撤手时，按同一帧号导出原尺寸帧：`{mdir}/run.sh python -B -m obj_retarget.pipeline frames {video} A/frames --frames 帧号...`

## 要写的
timeline（describe），content 写成：
{{"object": "一句话描述被搬动的物体", "prompt": "给分割模型的英文名词短语",
 "segments": [{{"frames": [a, b], "object": "状态", "surfaces": ["物体贴着的面"], "faces": "朝镜头的面（看得出时）",
               "person": "人在做什么", "blur": false, "notes": ""}}],
 "surfaces": ["视频里人或物体会接触的面"],
 "kinematics_hint": {{"dof_type": "free | hinge | slide", "axis_hint": "free | vertical | horizontal",
                     "hollow_grasp": false, "reason": "从原片看出的运动自由度与握持部位是否中空"}}}}
- object 的状态取 {states}：
  - rest：放着，没人碰；
  - held：人拿着，不碰别的面；
  - contact：人拿着，同时贴着某个面（比如一端着地、靠在柜子上）。
- `kinematics_hint`（单刚体显式运动自由度观察）：
  - `dof_type`：物体被自由搬运/翻转取 `free`；围绕固定铰链/合页旋转摆动（如门板、柜门、翻盖）取 `hinge`；沿固定滑轨平动不旋转（如抽屉、推拉门）取 `slide`。
  - `axis_hint`：`hinge`/`slide` 的主轴方向（垂直地面取 `vertical`，水平取 `horizontal`，不确定取 `free`）；`free` 物体写 `free`。
  - `hollow_grasp`：手抓握的把手/提手处是否能透过缝隙看到背景或物体后方（D 形把手、镂空提手孔、桥形拉手等），需要中空穿孔才能正确绕指抓握时填 `true`，实心无穿孔填 `false`。
- segments 要连续覆盖第 0 到第 {last} 帧；建议先打开帧号烧录视频 `{stamped}` 把握连续运动，再结合全片缩略图板 `{sheet}` 与按帧导出的原图核对起止帧号，viewed 里必须包含 `{sheet}`（一并列出实际打开过的 `{stamped}` 及导出的帧图）。

A/outputs.json 写 {{}} 即可。

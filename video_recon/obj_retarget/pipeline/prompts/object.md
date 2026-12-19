## 目标
综合全批视频的时间线，定下统一的物体描述、给分割模型的提示词，以及场景里会被接触的面。

## 输入
- 每个视频的时间线决策（目录里的 JSON）：
{timelines}
- 全片缩略图板：
{sheets}

## 要写的
- object（choose）：候选是各视频提出的提示词（相同的合并），choice 是全批用的那个，reason 写为什么。
- surfaces（describe）：content 写成 {{"surfaces": ["面的名词"], "notes": "..."}}
- A/outputs.json：{{"object": "一句话描述", "object_prompt": "提示词", "surfaces": ["..."], "kinematics_hint": {{"dof_type": "free | hinge | slide", "axis_hint": "free | vertical | horizontal", "hollow_grasp": false, "reason": "综合全批视频时间线的单刚体运动自由度与握持中空判断"}}}}
  - 汇总各视频的 `kinematics_hint`：若全批物体始终绕固定合页/铰链摆动则写 `hinge`（并标出 `vertical`/`horizontal`/`free`），沿固定滑轨平动则写 `slide`，可自由搬运则写 `free`；抓握部位存在明显中空拉手/提手洞时 `hollow_grasp` 写 `true`。下游 P9 会据此与多视频几何拟合联合验证并锁定自由度。

## 要记录的决策
每条判断写一个 JSON 文件，放在 A/decisions/。格式见 {repo}/obj_retarget/pipeline/decisions.py 开头的说明，
例子见 {repo}/docs/design/STAGED_PIPELINE.md 的 1.4 节。本阶段要有：
{decisions}
- choose 的 candidates 是你实际比较过的候选（工具给的，或你从视频里找到的），每个带 evidence（看板路径），
  能量化的写进 metrics。choice 是选中的 id，reason 写依据。
- viewed 列出你实际打开过的图。

## 结束前
1. 写 A/outputs.json（上面要求的字段）和 A/summary.json（一页以内：做了什么、结果、看过哪些图、遗留问题）。
2. 运行 `{mdir}/run.sh python -B -m obj_retarget.pipeline check {root} {stage} --item {item}`，它会列出还缺什么；补齐后再结束。

## 规则
- 不改仓库代码和文档。遇到代码问题：`{mdir}/run.sh python -B -m obj_retarget.batch issue {root} --title ... --details ...`；
  能在 A 下绕过就绕过，并写进摘要。
- 不伪造审核，不为了通过而放宽容差；失败的尝试留在 A 下。
- 只用本阶段给出的输入和它们引用的文件；不打开其他批次的结果。

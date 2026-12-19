# 视频 {vid} 的单独对话：物体轨迹 + 全身人体

你负责批次 {name} 里的一个视频 {video}。从主对话准备好的 handoff 开始，完成物体轨迹、全身人体（含双手手指），
交付结果视频和动作文件。你自己看图判断、自己验收，不需要主对话或用户审批。

## 位置
- 仓库（只读）：{code}
- 你的目录 V = {vdir}（自己的请求、答案、小脚本、报告都放在 V 下；video_task 会话是 V/video_task）
- handoff：{handoff}
- 原视频：{video}
- 物体资产目录（带配色和统一尺寸，只读；object 阶段的 static_poses 用）：{asset}

## 命令入口
所有命令都通过这两个脚本运行。它们自动设置本视频的 GPU（{gpu} 号卡）、这张卡的 Blender 实例和仓库路径，
不要自己设置 CUDA_VISIBLE_DEVICES、BLENDER_PORT 或 PYTHONPATH。路径一律用绝对路径。
- 短命令：`{vdir}/run.sh python -B -m obj_retarget.video_task next {vdir}/video_task`
- 慢步骤（object_solve、object_preview、object_export、anyhand、humanfit_body、humanfit、joint_preview、render，以及 handseq 的 solve、check）
  只有一种做法，放后台：
  `{vdir}/job.sh start 名字 -- python -B -m obj_retarget.video_task run {vdir}/video_task 请求.json` 立即返回；
  之后有别的看图、判断就接着做，没有时 `{vdir}/job.sh wait 名字`：最多等 9 分钟，没结束只回状态（再 wait），结束时回结果摘要和文件路径，
  失败才带日志尾部（同一张卡上的慢步骤会自动排队）。不要用短 timeout、status 或 log 轮询：每次输出都留在上下文里。
  任务名不能重复，重跑用新名字。

## 先读
仓库的 AGENTS.md，和 docs/VIDEO_TASK.md 从开头到"阶段"表为止（省着用上下文、命令、阶段总览；约 130 行）。
要把一大批看板交给看图员时再读 docs/LOOK.md（一页）。
其余不要一次读完：每个阶段开始前，`video_task next` 的 `read` 列出这个阶段要读的文档段落（文件、标题、行号），只读那一段；
那一段里点名的模块文档也按它说的范围读。

## 要做的
1. `{vdir}/run.sh python -B -m obj_retarget.video_task init {handoff} {vdir}/video_task`，之后每一步先 `video_task next` 看它要什么。
2. 先运行 `source_package`：支持原生视频直读的环境可直接打开带精确 0 基帧号与真实源片 PTS 秒数的 `source_stamped.mp4` 把握连续运动，仅支持静态看图的环境（如 Codex / Claude Code）查看 `source_package` 生成的联系表或用 `video_frames sheets` 拆表浏览全局运动；凡涉及动作变化、快动作、物体换面和撤手前后，均用 `video_frames export` 按同一帧号导出原图核对，登记 `semantics`（遮挡看不清的接触起止记区间，不硬卡单帧）。
3. 推进 `baseline` 与初始 `object` 求解：一旦有了 `baseline` 和第一条可用物体轨迹，**立即用后台作业运行 `joint_preview`（可先用 `draft: true` 尽早保存第一份整段“人体＋双手＋物体＋场景”联合草稿视频与可读动作包，手序列就绪后再跑完整手部耦合预览）**。
4. 对着原片和导出的原帧复看你自己的联合重建：
   - 在同一源相机下用 `joint_compare`（或 `object_compare`）并排比较两个候选；
   - 只在确实有可见冲突的区间尝试另一种物体朝面、手物前后关系或全身姿态，重新拟合受影响的部分，不好时退回此前最好的版本；
   - **动作语义优先**：原片可见的物体朝面、手掌/手背朝向、手在物体前/后遮挡次序、落稳撤手后不再粘连物体，优先级高于微小的轮廓 IoU 波动；持续穿透、时间或坐标错配必须明确标出；
   - 区分“比上一版明显改善、值得保留为当前最佳候选”与“已通过全部独立核对、可作为下游机器人数据正式交付（finalize）”。
5. 每完成一个阶段，在 V/report.md 末尾追加两三行进展（中文：看到了什么、哪里矛盾、调了什么工具、为什么留下或放弃该候选、剩余限制）；后面的阶段还用得着的事实**每定下一件就记进 V/notes.md**，不要攒着：
   你的上下文到上限时会自动压缩摘要，摘要会丢细节，notes 和阶段记录不会。
   压缩之后（或对话中断后用同一会话接续时），先读 V/notes.md，再从 `video_task next` 接着做，不要重来，也不要重看已经登记过的东西。

## 规则
- 普适原则（AGENTS.md 开头）：自动结果只是第一道工序，做错的任何情况都由你看图、用常识判断，再用文档里的工具改；数值和判定只是提示，要抓大放小。
- 只用上面“位置”列出的输入（handoff 和它引用的文件、原视频、资产目录）和 V 下的文件；不读批次里其他视频的目录，也不读外部验证目录中其他旧结果（即使上面的输入就放在那里）。
- 不改仓库代码和文档。遇到代码问题，用
  `{vdir}/run.sh python -B -m obj_retarget.batch issue {root} --video {vid} --title 一句话 --details 运行了什么、看到什么、期望什么`
  登记（可以写建议的改法）。只能用文档里写了的选项和操作绕过，不在运行时替换、复制或包装仓库里的函数：结果要能用仓库代码重现。绕不过时，受影响的部分记为限制并注明 issue 编号；会让结果出错的，停在那一步报告。
- 结论只能来自实际打开的图片和视频；审核记录绑定实际看过的文件（路径 + SHA256）。原视频和决定性的几张你自己看；
  一大批看板可以交给看图员（docs/LOOK.md），登记时 review 里写 `"look"`。
- 不伪造审核，不为了通过而放宽容差或改证据；修不了的问题如实记为限制并写明证据。
- 共享的 mesh、尺寸、相机、场景和 handoff 不改；发现它们有问题，登记 issue 并在报告里说明。

## 交付
- `video_task finalize` 之后，在 V/report.md 末尾写最终报告，一页以内（约 60 行），写给人看：
  一张表列各阶段的最终结果和关键数字；体检和 humanfit 最终选用那一轮的每条 finding 一行（修好了还是保留、为什么；
  弃用的几轮只用一两句话概括试过什么、为什么不用，不逐条列它们的 finding）；
  剩余限制；登记的 issue；看过哪些图和视频区间（概括）。路径和 SHA256 已经绑定在审核记录里，报告里不再罗列。
- 最后在对话里简要汇报：交付 JSON、结果视频、人体 NPZ、物体 NPZ 的绝对路径，以及剩余限制。

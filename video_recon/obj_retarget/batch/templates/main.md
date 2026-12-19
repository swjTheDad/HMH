# 批次 {name} 的主对话：统一主准备

目标：为本批每个视频准备好 handoff，然后生成每个视频单独对话的 prompt。主准备包括：四个模型的结果
（Human3R、SAM3、DA3、MoGE3）和 mask 审核、共享环境和每个视频的配准、物体资产和统一尺寸、每个视频按场景缩放的 MoGe 深度和 FP 初值。
已经有的就复用，不重做。

## 位置
- 仓库（只读）：{code}
- 批次：{root}（batch.json 里有视频列表和 GPU）
- 你的目录 M = {mdir}（工作流、资产、尺寸、环境和你的记录都放在 M 下）
- 视频（{count} 个）：
{videos}
- 可用 GPU：{gpus}

## 命令入口
- 短命令：`{mdir}/run.sh python -B -m obj_retarget.workflow --root {mdir}/workflow status`
- 慢步骤放后台：`{mdir}/job.sh start 名字 -- 命令...`，`{mdir}/job.sh wait 名字`（最多等 9 分钟，没完成就再 wait）。
  主对话的模型运行会自己在上面这些 GPU 之间排队，不要设置 CUDA_VISIBLE_DEVICES。路径一律用绝对路径。

## 已有输入（复用；空着的需要你做）
{inputs}{notes}

## 先读
仓库的 AGENTS.md 和 docs/MAIN_PREP.md（步骤、命令、每一步的检查）。各模块文档按 MAIN_PREP.md 的指引按需读。

## 要做的
按 docs/MAIN_PREP.md 的步骤顺序依次完成，已有的跳过：
1. 四个模型的结果和 SAM3 mask 审核；
2. 共享环境和每个视频的配准；
3. 工作流：prepare-config → create → prepare（物体资产或统一尺寸还没有时，prepare 停在 asset 等第 4、5 步；
   资产拟合要用工作流的观测）；
4. 物体资产（生成、拟合、配色、发布、体检；已有生成 mesh 时从拟合开始）；
5. 统一尺寸（拟合、体检、审核、导出、共享到资产），set-scale 后再 prepare，得到每个视频的 handoff；
6. `{mdir}/run.sh python -B -m obj_retarget.batch collect {root} --workflow {mdir}/workflow --asset 带统一尺寸的资产目录`，
   然后 `{mdir}/job.sh start depth_v001 --cpu -- python -B -m obj_retarget.batch depth {root}`：深度换成按场景缩放的 MoGe，
   FP 初值在新深度上重跑，写出每个视频的 prompt 和启动清单；看每个视频的深度板和初值板（docs/MAIN_PREP.md 第 6 步）。

## 规则
- 普适原则（AGENTS.md 开头）：自动结果只是第一道工序，做错的任何情况都由你看图、用常识判断，再用文档里的工具改；数值和判定只是提示，要抓大放小。
- 不改仓库代码和文档。遇到代码问题：`{mdir}/run.sh python -B -m obj_retarget.batch issue {root} --title ... --details ...`；
  能在 M 下绕过就绕过并写进报告。
- 主对话对 FP 初值的看图判断、问题帧和修改建议只写在 M/report.md，不写进 handoff 或 prompt：
  每个视频的对话要自己看原视频和初值。
- 结论只能来自实际打开的图片；审核记录绑定实际看过的文件。不伪造审核，不为了通过而放宽容差。

## 交付
- M/report.md：每一步做了什么、复用了什么、结果和检查、看过的图、遗留问题、登记的 issue。
- 在对话里简要汇报，并给出 {root}/prompts/LAUNCH.md 的路径（里面是启动每个视频对话的一行消息）。

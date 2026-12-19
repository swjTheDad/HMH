## 目标
全批看一遍物体资产和 FP 初值，只查系统性错误：同一种错出现在很多视频里，多半是资产（形状、尺寸、朝向）的问题。
个别帧的问题留给每个视频自己的对话，这里不处理。

返修后的第一件事是用新结果复查上一轮的原问题，记录实际修改、改善与剩余错误，再检查其他部位。
支撑和图像冲突时，先确认源图材料点与网格对应，优先不同观察角度（同一姿态多帧不是多个独立视角）；
比较现有 pose/shape 及 supported 解，必要时用 landmarks 的 focal_scales 检查相机敏感性。
一次优先做最能区分原因的试验，不要求穷举。局部形状修改和它需要的标定一起交给资产阶段；
源图明确显示缺失结构或错误布局时可以重建。几次拟合失败本身不证明网格必须重建；缺证据就说明缺什么。

## 输入
- 资产（P7 自动修正：少量帧拟合出的比例和统一尺寸，没有人工审核）：{asset}
- 资产的看板（decisions.jpg：每个比例的拟合和它们的分散；shape.jpg：生成和修正后的形状；poses_*.jpg：每帧的轮廓）：
{asset_boards}
- 资产修正的验收：{correction}
  - 尺寸依据和形状分开判：verified（有拟合帧压在场景的面上，图也对得上）；unverified（没有一帧接触已知的面，尺寸就是深度图的值，
    没有拟合；或者接触的那几帧和图对不上）；conflict（几段视频反推的尺寸互相矛盾）。后两种在体检里各有一条 finding。
- 前面的阶段重做后，资产没能沿用的以前接受的编辑：{dropped}
  - accept：修正的检查都过了。证据不够的比例仍保持生成时的样子，以 decisions.jpg 为准。
  - uncorrected：比例保持生成时的样子，只拟合了尺寸。原因写在后面：可能是没有一帧的轮廓够准，也可能是修正没通过自己的检查。
- 资产体检的 finding：
{findings}
- 全批并排板：{board}
- 单刚体运动自由度自动识别与拟合（P9）：{kinematics_summary}
  - 运动学诊断板（打开核查轨迹与拟合轴/铰链是否符合视频真实运动）：{kinematics_board}
  - 运动学 JSON：{kinematics_json}
- 每个视频的初值板：
{seed_boards}
- 每个视频的对称姿态板（FP 初值的各个对称姿态；只是线索）：
{alike_boards}

## 要写的
- seeds（approve）：checks 逐项（整体跟丢、跟错物体、尺寸明显不对、朝向系统性错误、资产形状和视频里的物体对不上），以及 verdict。
- 系统性错误需要回到资产时，另写一条 reopen（target: {{"stage": "asset", "scope": "batch"}}），why 写清楚看到了什么。资产阶段是自动计算，reopen 必须带 edits，告诉它这次怎么做。
  这一轮看到的、互不冲突的问题写进同一条 reopen，不要一轮只提一个：几个开口可以一起；标定（写在最前）后面可以跟开口；
  形状只能带它自己的标定；部件计划只能单独一条（它从生成的网格重做）。同一个请求在同一版资产上不会执行第二次，
  同一个请求连续两轮重做后还提、或者连续两轮重做后资产没有任何变化，这一阶段就失败、等人来看：没有新东西就不要再送回，
  把剩下的写成限制。
  - 部件比例错（某一段相对其他段太粗、太长或太大）：写一份部件计划（asset-fit-plan/v1：沿轴分段，每段要测的截面方向；字段见 docs/ASSET_FIT.md），`"edits": [{{"kind": "plan", "plan": "<计划的绝对路径>", "why": "看板上看到的部件问题"}}]`。看板上姿态大体对、只是形状没对上时，可以附 `"settings": {{"max_contour": 比例}}` 放宽轮廓门槛（轮廓平均偏差占掩码对角线的比例，默认 0.0125，另加半个像素的分辨率下限），why 里写明依据。
  - 缺开口：见下一条。
  - 静止时物体站错了（侧躺、倒立、靠一个不承重的细软附属件撑着），而原图显示它立在自己的承重部位上：写一份标定请求
    （asset-calibration-request/v1，见 docs/ASSET_FIT.md 的 "Calibration"）：承重区域（资产规范坐标里的盒子：它实际着地的那部分）、
    不承重的附属件、各静止片段的承重方式和支撑面，`"edits": [{{"kind": "calibration", "request": "<请求的绝对路径>", "why": "..."}}]`。
    资产保持现在的形状，只按这个支撑重新定姿和估尺寸。
    自动重标定还是被不交互部位的轮廓拉偏（承重部位斜、交互部位对不上）时：在原图上标几处看得清的结构点（交互和承重部位优先，
    留几个做留出），用 `asset_fit landmarks` 带 `support`（这份请求）和 `scene` 求解，看 pose_supported 变体（静止片段贴在
    支撑面上，只剩面内位置、偏航和全片尺寸）的留出残差和 mesh_board.jpg；认可就在 calibration 里加 `"solution": "<solution_pose_supported.json>"`
    和 `"solution_sha256"`，资产阶段原样发布这份解（不再重新拟合）。
  - 比例有原图证据（结构点比较，`asset_fit landmarks`）而自动修正修不了：用 shape_patch apply 在这个资产的网格上做
    以包围盒中心为支点、体积乘积为 1 的比例候选，写一份只批准形状的审核（shape-patch-review/v2），
    `"edits": [{{"kind": "shape", "record": "<patch_record.json>", "review": "<审核>", "why": "..."}}]`，可以再跟一条 calibration。
    尺寸由资产阶段重估。
  - 错的不是资产而是场景或网格时，送回它（target 写 scene 或 mesh，带 why 和证据；一轮只送回一个上游阶段）。例如物体在
    结构点上用自由位姿对得上（asset_fit landmarks 的 pose 变体），可放到支撑面上就对不上（pose_supported 的留出残差大），
    而且几个静止片段的自由解都要求支撑面朝同一个方向（报告里的 support_up_camera 一致）、和场景的面差几度：场景的面斜了
    是一种解释，但这几段共用同一个网格、承重区定义和相机，它们一起错也会这样。先用一个最能区分的试验分开（换承重区再解、
    面上矩形的 plane_check、人脚的平面、相机焦距），确认是场景再送回。why 里写平面先验：{{"surface": 面名, "video": 视频, "frame": 帧, "up_camera": support_up_camera,
    "sigma_deg": 把握（度）, "evidence": 精确解和看板的路径}}，可再加 plane_check（面上的矩形）或人脚的证据。场景重做后，
    资产、初值都会重做；资产上已接受的形状/标定编辑会列为欠的，下一轮在新资产上再请求。
  - 自动修正做不到、证据也不够写计划时：不要 reopen。写 seeds（approve）accept，在 checks 里写明这个资产的限制（哪一部分不对、大概偏多少），交给视频阶段处理。
    但物体在视频里对不齐、站不住、接触面不对这类核心错误不能写成限制。
- 资产缺开口或拉手中空被封堵时（如提手孔、把手槽、D 形/桥形把手下方应透空却被单视角建模填成实心蹼），后面手的接触一定会错，这也是资产的系统性错误。判断依据：原图清楚显示物体上有开口或镂空桥形把手（能透过它看到背景或物体内部，手指伸进去/穿过），而资产上那里是封住的面或几毫米的浅凹（若体检报 `bridged-opening` 也会给出裁剪放大板）。处理步骤：
  1. 画出各面：`python -B -m obj_retarget.asset_fit opening-faces {asset} A/opening_faces`（从外面看每个平面，u 向右、v 向上）。
  2. 每个开口在 A/ 下写一个请求（asset-opening-request/v1，字段见 docs/ASSET_FIT.md 的 "Openings the mesh lacks"）：
     - 盲孔/带沿口槽（默认 `"mode": "pocket"`）：面、入口在面上的中心和大小（按面的比例）、入口深度（沿口厚度）、后方空间 `behind`、原图证据帧。
     - 贯通孔/中空拉手桥洞（`"mode": "through"`）：用于需要贯穿出另一侧背景的提手洞或桥形把手镂空，指定 `face`、`centre`、`size`（严格留在面内以保留完整把手桥柱）、`"mode": "through"`（无需 `behind` 和盲孔深度），工具会精确贯通并验证拓扑亏格 +1、桥柱未断裂、人手距离场可分辨。
  3. 在那条 reopen 里加 `"edits": [{{"kind": "opening", "request": "<请求的绝对路径>"}}]`。资产会在现有版本上挖出开口，不重算比例和尺寸。
     开口的 grid 检查按人的毫米做（人体拟合的距离网格默认 2.5 mm 一格）。沿口比两格还薄而原图确实这么薄时，在这条 edit 里加
     `"settings": {{"grid_step_mm": n}}`（n 取检查记录里最小的 grid_step_mm_needed 或更小）；资产会记下这个步长，交接时自动传给人体拟合。
     每个请求都在你看到的这个资产上写，并把 faces.json 里那个面的 `frame` 抄进请求：同一次 reopen 有几个开口时，后面的开口会在前面挖过的版本上校验这个面没变。
  4. 下一轮审核时，资产看板里会有每个新开口的 board.jpg。要实际打开，并写进 seeds 决策的 viewed：没看过的开口不能 accept。
  印刷的深色标记、阴影都不是开口；看不清是不是开口时不要提。
- 运动自由度核查（`kinematics_board`）：
  - 当自动识别的 `dof_type`（`free` / `hinge` / `slide`）与所有视频真实运动一致（且 `hinge`/`slide` 投影后的 `seeds.jpg` 贴合原图）时，在 `seeds`（approve）的 `checks` 中记 `"kinematics": true` 并把 `kinematics_board` 列入 `viewed`。
  - 若识别错误（例如实际是自由刚体却被锁成了 `hinge`，或实际是固定合页摆动/滑轨平动却被判成了 `free`，或 `q_range` 过窄），写一条 `reopen`（`target: {{"stage": "seeds", "scope": "batch"}}`），在记录中写明 `why` 和 `"kinematics_override": {{"dof_type": "free|hinge|slide", "axis_hint": "vertical|horizontal|free", "q_range": [lo, hi]}}`（`q_range` 可选），P9 会立刻基于原始 6-DoF 观测重算运动学并重投影全部 1-DoF 初值（无需重做场景和资产）。
- 资产体检的 `size-basis` 是尺寸没有依据：没有一帧拟合帧接触已知的面，尺寸取深度图的值，没有拟合。原图里物体有放在面上
  （人的手可以扶着它）的时刻而采样没取到时：写标定请求，`bearing` 写它那时着地的部位，`rests` 里写出那一段帧、mode（rest 或 lean）
  和支撑面，`"edits": [{{"kind": "calibration", ...}}]`，那一段会补一帧接触帧。原图里物体始终没立在已知的面上时：记成限制（尺寸来自深度图，
  由它推出的长度都带这个不确定）。`size-basis-image` 是接触的那几帧和图对不上（只拟合尺寸的回退帧、站错的静止帧）：看姿态板，
  按 route 修姿态或形状，修不了记限制。`size-no-consensus` 是几段视频反推的尺寸互相矛盾：查偏的那段的配准和静止姿态，不要取平均。
  `proportion-unverified:<截面>` 是拟合想改这个截面（数值在 finding 里）但没法验证，所以保持生成时的样子：看 decisions.jpg、
  shape.jpg 和姿态板，图上确实是这样就写部件计划或形状编辑，否则记限制。
- 资产体检的 `pose-ambiguity` 是共享静止标定仍有材料身份歧义：先看备选分支和源图，用 landmarks → supported solution
  或 calibration edit 解歧，再重建资产。P7 发布的最佳分支只是供本轮审核，P11 静态导出不会导出有歧义的那个静止组（只跳过那一组，并写明）。
  `static-*` 的 finding 按物理静止姿态合并：同一个静止姿态被采样多次时只有一条，`sets` 列出所有样本。
  `static-penetration` / `static-contact_not_lowest` 要打开支撑侧视，检查完整网格最低处及承重区；不能用凸包最小 gap
  代替每条腿/底座的接触检查。`holdout-absolute` 即使比初值改善也须看源图、遮挡/mask 和结构，按体检 route 处理。
  `outline-misfit` 是整体轮廓对上了、局部还偏得远（各样本中位数超过物体尺寸 5%）：打开它的 outline 看板（绿是原图轮廓，
  红是网格，红色填充是网格伸出原图的部分，蓝色是原图有、网格没有的部分），先判断错在 mask、姿态还是某个部件的尺寸或位置，
  再按体检 route 处理；部件布局错了，带着看板作证据重开 mesh 或做形状编辑。
- FP 初值中，近似对称的物体（轮廓转 90°/180° 后一样）落在错误的对称姿态，不是资产错误：资产重算会得到同样的结果。
  这类问题记在 checks 里，留给每个视频，不要 reopen。上面的对称姿态板画出了每个视频的所有对称姿态，
  品红是网格自己的凹处（孔、提手内侧）。判断时以几何特征为准，涂色可能从不同姿态的帧拼起来。
- 每个视频初值的跟踪统计（跟踪器自己对每一帧的判定，只是提示该看哪里）：
{tracking}
  标了"跟丢"的视频（能判断的帧里 poor_fit 不少于 tracked，或者没有一帧能判断）不能靠沉默通过：打开它的初值板。是资产、网格或场景的
  系统性错误就 reopen；只是这一段跟丢，写一条 scope 为该视频 id 的 exception（failed_checks 写 seed_tracking，why 写看到了什么，
  impact 写视频阶段要从哪里重新求解）。
- A/outputs.json：{{}}

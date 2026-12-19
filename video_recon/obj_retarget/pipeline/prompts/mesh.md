## 目标
为本批被操作的物体生成三维网格：形状和比例要对，尺寸不用管（P7 会按场景统一）。按 {repo}/docs/ASSET_RECONSTRUCTION.md 的流程做：选清晰视图、补全遮挡、规范视角、抠图、Hunyuan3D-2mv 生成，再看三维结果。

## 输入
- 物体：{object}
- 视频：
{videos}
- 物体遮罩和观测：主准备 P6 的工作流 {workflow}

## 要写的
- views（choose）：候选是你看过的清晰帧（视频 id 加帧号），choice 是用来生成的那几张，reason 写选用和弃用的理由（遮挡、模糊、出画）。
- mesh（approve）：写你实际看过的三维视图（几个方向），verdict 写能否交付，reason 写比例、整体形状、关键结构（把手、孔、凹槽、可动件）是否保留。
- A/outputs.json：{{"mesh": "网格的绝对路径", "views": ["用来生成的图"], "limits": ["没能保留的结构"]}}。mesh 交简化后的那个：
  `scripts/prepare_mesh_lod.py --input 原始网格 --output 目录 --faces 10000`（保留全部部件，原始网格留着）。
  几十万面的原始网格会让后面的 FoundationPose 渲染显存不够。

## 怎么判断
- 整体形状或比例错了（多了或少了部件、拉伸变形）：重做，不交付。
- 细小结构生成不出来（孔被封住、只剩浅凹槽、纹理）：写进 limits 和 mesh 决策的理由，交付整体正确的最好版本，不要因此卡住整批。后面的物体轨迹和人手阶段会从 limits 知道这一局限。
- 只用本批的视频和产物，不读外部数据集目录下的任何东西。
- GPU 用 {mdir}/run.sh 或 job.sh，它们会在本批的卡上排队。

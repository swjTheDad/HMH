## 目标
建立这批视频共用的场景（人和物体会接触的面），以及每个视频到这个场景的相机配准。

## 输入
- 审核过的四模型结果：{paths}
- 物体和面的汇总：{object}
- 各视频的时间线：
{timelines}

## 做法
按 {repo}/docs/MAIN_PREP.md 第 2 步和 {repo}/docs/BATCH_ENVIRONMENT_COLDSTART.txt 第 2 节起做：
选参考视频和训练视频、圈区域、拟合共享场景、做每个视频的配准（包括要不要重估焦距）、交付。工作文件放在 A 下。

## 要写的
- views（choose）：参考视频和训练视频。
- surfaces（choose）：场景由哪些面组成、每个面用了哪些区域（evidence 是区域看板），
  以及人站在哪个面上（fit 请求的 person_support；看不到人脚下的面就写 null，不要把物体放的桌面当成人的地面）。
- camera（choose，每个视频一条）：candidates 是这个视频的配准候选（原焦距、重估焦距、不同参考帧），
  metrics 写各自的误差，choice 是采用的那个。参考视频也要写：焦距默认取 DA3 和 MoGe 估计的几何平均
  （prepare 的 "focal"，证据在每个视频的 preparation.json 的 focal 里，见 docs/BATCH_ENVIRONMENT_COLDSTART.txt），
  两个估计相差超过两成或相机在动时说明你的判断。
  默认焦距仍是估计；两个估计接近不等于独立验证过。图像与支撑冲突时，先看有依据的场景线条和配准；
  已有网格和运动初值时，可用 asset_fit landmarks 的 focal_scales 比较。候选在有依据的范围内取值，粗倍率未改善不能排除邻近修正；
  缺少可靠线索时说明不确定性，不假设所有房间都有直角，也不靠改变相机迁就错误标点。
- scene（approve）：checks 逐项（各面贴合原图、每个视频的叠加），以及 verdict。
- 场景被后面的审核送回、why 里给了某个面的朝向证据（平面先验：物体静止时的结构点解、面上的矩形 plane_check、人脚）时：
  拟合请求里加 plane_priors（格式见 docs/BATCH_ENVIRONMENT_COLDSTART.txt 的 fit 请求），这个面的倾斜就听先验、深度只定它的
  位置；看拟合报告的 plane_priors（前后各差几度）和边线、交线残差，先验和图上的线冲突就写出来，不要硬压。
- A/outputs.json：{{"definition": "交付的 definition.json", "manifest": "batch-environment/v1 manifest（每个视频的相机和配准）",
  "scene": "共享的 scene.json"}}

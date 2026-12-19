### 这一段要完成的
登记 humanfit（docs/VIDEO_TASK.md 的 humanfit 第 2–5 步）：上一段已经在后台按选定的手轨迹起了全身拟合，先读它的结果。
- 打开 overview、hands、timeline 和每张 finding 看板（同时核对全身头顶-肩-脚底与源片真人的整体比例及地面支撑是否一致）；先找原因再改：手轨迹内的手的问题回 handseq 改线或补 `keys` + `import-key`，空闲肢体被拉偏或非握持过渡帧轻擦用 `humanfit_local`（`free_hand`），骨穿和腕越界先确认时序和握法再试 `humanfit_repair`。
- 抓大放小，严格区分 `limitations` 与 `escalated`：接触、掌背朝向、五指包握和无持续穿模是核心，真的错要修；经源片与三维侧视核对确认无实质三维错误（如遮挡期 HaMeR 读数偏差、单目深度残差、几帧几毫米边界容差）的项归入 **`limitations`**（不影响 `completed_self_reviewed` 交付），只有确实修不好且会导致下游动作不可用的严重三维缺陷才放入 `escalated` 或 `blocker`。
notes 里这一段至少写：最终用的 run；修了什么、怎么修的；escalated 和保留的限制（帧段、现象）；交付时要写进 limitations 的内容。

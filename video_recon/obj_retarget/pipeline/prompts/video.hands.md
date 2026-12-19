### 这一段要完成的
定下双手序列（docs/VIDEO_TASK.md 的 humanfit 第 1 步和 docs/HANDSEQ.md），并按它起全身拟合：
1. `op handseq` 建 bench；独立源片标注交给没有对话历史的新实例；沿时间看时间条，每段每只手写一行。
2. 求解、检查、看复查板（`op handseq_solve` 一次做完这三样），回答每个 agent flag（改线或写明理由确认），直到没有未回答的；
   solver flag 登记 issue。先把线想清楚再求解：一只手每 100 帧要解一两分钟，一次改完能确定的所有行，不要一行一行地试；
   没改的那只手、只改了文字的行不会重解。
3. 用后台作业起全身拟合：`op humanfit`，options.hand_tracks 写最后那一轮的目录。写 notes，结束本轮，不必等它跑完。
notes 里这一段至少写：最终的线（每行一句：哪只手、帧段、握哪里、为什么）；各版本改了什么；确认保留的 flag 和理由；
独立标注和你的线不一致的地方及裁决。

先看 `BENCH/regions.jpg` 确认物体的三维内禀面（`F1..Fn`）、相邻棱（如 `F2/F3`）和长轴分段带（`B1..B10`）：
- **优先使用物体的三维语义面带（`F` 与 `B`）书写接触行**：三维面带随物体运动和旋转保持内禀一致，且柱状 `B` 带覆盖 360° 全周表面（例如细杆包握写 `palm <-> ring/pinky.pad @ B1-B2; index/middle.pad @ B1-B2; thumb.pad @ B1-B2`，箱面/箱棱承托写 `palm @ F3&B3-B7; fingers.pad @ F3&B3-B7; thumb.pad @ F2/F3&B3-B7`）。不要在已有 `F`/`B` 区域的 `hold` 承重段用单帧二维像素 `pin` 或 `image_disk` 替代三维面带（单帧二维投影无法绕到柱面/箱棱背侧形成对置包握）；仅在无 `F`/`B` 可区分的纯局部表面点时才辅助使用 `pin`/`image_disk`。
- **写全参与握持的掌指解剖部位，善用 `keys` 关键帧初值**：柱状握杆或双侧抱箱时，即便外侧手指（无名指、小指）在单帧里被遮挡，也应按真实握法把 `palm`、`index/middle.pad`、`ring/pinky.pad`、`thumb.pad` 完整写入接触式，切勿只写拇食指而让其余手指悬空退回平摊零位。若某只手在持物段缺少可用 `AnyHand` 读数，或两轮 `handseq_solve` 后仍有明显指形平摊/穿模/翻腕，立即用 `humanfit keys` 工作台精修关键帧并经 `handseq import-key` 作为 `--start` 初值引导，手腕旋向有歧义时结合 `wrist_seeds` 看板选定。

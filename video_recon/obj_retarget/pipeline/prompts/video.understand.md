### 这一段要完成的
登记 semantics、baseline、active、references、anyhand（docs/VIDEO_TASK.md 的对应小节）。计算和你的看图要重叠起来，不要一个等一个：
1. 没有会话时先 `video_task init`。完整看一遍原视频，登记 semantics（双手、双脚、身体支撑、物体状态和环境先验）：
   用 `video_task step`，请求里写 `"advance":"quick"`，一分钟内回来 baseline 看板、双手总览和物体会话。
2. 马上起一个后台作业跑分钟级的候选：`V/job.sh start solve1 -- python -B -m obj_retarget.video_task step S --json '{{}}'`
   （普通的物体求解，不占你的时间，也不占卡）。
3. 同时看 baseline 看板登记 baseline；读双手总览、细看、定锚点、审核参考图，登记 active
   （`video_task record` 和 `video_task hands` 的读数、看板、审核命令不等后台的求解）。
4. active 登记后再起一个后台 `step`，请求写 `'{{"advance":"quick"}}'`：导出参考图、跑 AnyHand，约一分钟
   （它们不等物体求解：求解不占卡，人和手的操作另有一把锁）。结束后逐张核对 AnyHand 读数，登记 anyhand。
5. anyhand 登记后起第三个后台 `step '{{}}'`：只拟合人要读已接受的 AnyHand 读数，这时才算（和还没算完的普通求解同时算），
   接着是带握点的物体求解和比较。
   然后写 notes 并结束本轮，不必等它跑完：下一段（物体轨迹）的会话在这些作业结束后开始。
notes 里这一段至少写：整段动作的时间线（谁在哪几帧碰、握、放、换手）、哪些帧看不清及你的推断依据、物体的对称性或容易认错的姿态。

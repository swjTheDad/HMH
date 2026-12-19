## 目标
审核视频 {item} 的物体 mask（SAM3），三选一：
- 保留；
- 排除一部分（混进了别的东西）；
- 重新框选后重跑（跟丢了，或只跟到物体的一部分）。

## 输入
- 当前的 mask 登记：{paths}
- 这个视频的审核包：{packet}（boards 里是要看的看板，包括全片 16 帧时间线）
- 这个视频的时间线：{timeline}（物体在哪些帧可见、什么时候被挡）
- 提示词：{prompt}。锚点和排除的写法见 {repo}/docs/BATCH_ENVIRONMENT_COLDSTART.txt 第 1 节。

## 要写的
- mask（choose）：candidates 是 keep、exclude、reanchor（各写你看到的情况），choice 选其一。
- A/answer.json：
  - keep 或 exclude：按审核包的 answer_template.json 填（actually_viewed、reviewer、notes、boards；exclude 还要 selection）；
    boards 保留模板的必看看板；补充诊断图记在决策的 viewed 中，它们帮助判断，不替代正式看板。
    模板有 selection_base 时保留它，只填写本轮还要删的区域。object.last_exclusion 记录上轮删掉的像素数和帧段，必看看板含变化最大的帧。
  - reanchor：{{"video": "{item}", "decision": "reanchor", "anchors": [{{"frame": 帧号, "box": [x0, y0, x1, y1],
    "points": [[x, y]], "labels": [1], "notes": "这一帧里看到的物体和框选依据"}}]}}（像素按原视频尺寸）。
- A/outputs.json：{{"answer": "A/answer.json 的绝对路径"}}

编排器会合并所有视频的答案再执行；mask 变了的视频会再交回审核。

## 抓大放小
mask 是后面各阶段的证据，不是答案本身。重新框选只为跟踪本身错了：跟错物体、跟丢、或物体的一大块整段没跟上。
确认混入了背景物体或其他人时，用 exclude 去掉有源图依据的错误区域；短暂出现也不能当作普通边缘偏差。
看不见、被挡或模糊的区域保留不确定性，不凭空补正像素。先判断错误会不会影响物体身份、姿态、支撑或接触。
局部的小缺陷（手边被挡的一小块、几帧里边缘多一点少一点）就选 keep，在 notes 里写清在哪、哪些帧、为什么不影响
（物体是谁、在哪、怎么动都没变）。重框一轮没修好的小缺陷，也按这个处理；同一个视频重框两轮之后，只能 keep 或 exclude。

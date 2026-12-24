# Taylor–Green 涡：从流函数到指数衰减

audience: undergraduate

## sq_hook | 开场：手绘提问卡

scene: scenes/hook.py

- b005 | 涡为什么会自己消失
  claims: HOOK-SCHEMATIC
  visual: V0
  intent: 用一个可以自己回答的问题开场，而不是先摆公式
  takeaway: 先有疑问，再看结构
  narration: 先问一个问题：涡为什么会自己消失？这是一张手绘示意。

## sq_tg | Taylor–Green 单序列

scene: scenes/taylor_green.py
model: tg2d
controlled_variable: 色标（左固定 ±1，右逐帧归一化）

- b010 | 一个能算干净的初值
  claims: TG-IC
  concepts: taylor-green, stream-function
  visual: V3
  intent: 先给观众一个可以完整追踪的对象，而不是一堆方程
  takeaway: 这是流体里少见的、有闭式解的初值
  narration: 先看泰勒-格林涡：两个正弦叠成的初值。

- b020 | 散度为零是写出来的，不是凑出来的
  claims: DIV-FREE
  concepts: stream-function, divergence-free
  visual: V3
  intent: 让观众看到"无散"来自流函数的结构，而不是数值技巧
  takeaway: 速度写成流函数的导数，散度自动为零
  narration: 速度写成流函数的导数，散度就自动为零。

- b030 | 涡量是速度的旋度
  claims: CURL-OMEGA, VIS-COLOR
  concepts: vorticity
  visual: V3
  intent: 把红蓝旋向与箭头方向对齐，避免"颜色好看但没有意义"
  takeaway: 红蓝对应两种旋转方向，不是冷热
  narration: 涡量是速度的旋度：红顺时针，蓝逆时针；右边是逐帧归一的示意色标。

- b040 | 衰减率就是四倍粘性
  claims: TG-DECAY, NUM-VALID
  concepts: viscous-decay
  visual: V3
  intent: 让解析曲线和数值点在同一张图上重合，而不是各画各的
  takeaway: 数值解与解析解重合到机器精度
  narration: 粘性抹平涡量，衰减率正好是四倍粘性。

## sq_tg3d | 抬到三维：涡管
  scene: scenes/tg3d.py
  model: tg3d, cloud

- b050 | 三维初值
  claims: TG3D-INC
  concepts: taylor-green-3d
  visual: V1
  intent: 让"无散"从二维的四个漩涡变成三维的一排涡管，结构更直观
  takeaway: 同一个解析初值抬到三维，涡量沿 z 排成管子
  narration: 把同一个不散场抬到三维，涡量织成一束束涡线。

- b060 | 这是采样，不是等值面
  claims: TG3D-INC, TG3D-NOEVOL
  concepts: volume-sample
  visual: V1
  intent: 防止观众把点云当成精确的等值面
  takeaway: 点云只是 |ω| 的采样示意，而且只有初值
  narration: 这些点是涡量的采样示意：只有一个瞬间的初值，没有演化。

## sq_vol | 体渲染：MIP
  scene: scenes/volume.py
  model: volume

- b070 | 沿视线取最大
  claims: VOL-MIP
  concepts: volume-rendering
  visual: V2
  intent: 用一条视线讲清 MIP 在做什么，而不是展示"酷炫体积"
  takeaway: 每个像素取视线上的最大值
  narration: 体渲染的 MIP，是每条视线取最大值。

- b080 | 深度被压平
  claims: VOL-MIP, VOL-DEPTH
  concepts: volume-rendering, projection-flatness
  visual: V2
  intent: 说清 MIP 的代价，避免观众以为能读深度
  takeaway: 这是投影示意，能看结构，不能量距离
  narration: 它把深度压平，这是一张投影示意，能看结构、不能量距离。

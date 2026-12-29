[本体接口 · Python]
已预置 robot、np、math，直接调用（勿 import robot）。顶层语句可在生成期间开始执行。同臂按序执行，异臂独立执行。独立动作优先用 wait=False 连续提交，运动可跨轮继续，空闲臂可随时接新动作。保存返回值，异步调用读 .status 查看进度，完成后再用结果字段。未捕获异常中止余下语句。

robot.find(target=None, *, prompt=None, at=None, box=None, refresh=False, wait=True)
  查找或复用视觉跟踪。新目标须传 target 和 prompt，不能只传 prompt。target 用物体的真实名称，不能用变量名代替，如 b = robot.find("盒子", prompt="blue box")。第一位置参数就是 target，勿重复传入。prompt 用简短、通用的英文类别词，必要时加材质、颜色或形状，省略专名、用途、动作和持握关系。未分割出候选时优先改用更宽泛的类别词。
  已有跟踪可按 target、at=(u,v) 或 box=(x0,y0,x1,y1) 查询（at 与 box 二选一，用头部相机原图像素）。多个目标可用 wait=False 批量提交，读字段也会等待。先检查 .found，为 False 时读 .reason，不得对该结果抓取或移动。为 True 表示命中，仍可能缺少某项几何。
  几何未确认时相应字段为 None，.geometry_missing 列出缺项。需要补观测时用 robot.find(obj, refresh=True) 按原对象、编号或名称在新帧重测一次，可改 prompt。读 .refreshed 和 .refresh_reason 判断这次重测，失败时保留已有几何。
  执行器实测和跟踪列表见每轮 Observations。find 返回的跟踪对象字段：.label、.found、.reason、.visible、.attached、.center、.top、.bottom、.size、.geometry_version、.geometry_missing、.observation_source、.first_pickup_center、.last_pickup_center、.tilt、.max_tilt、.shape、.velocity、.remembered。remembered 为真时仅用于避障；first_pickup_center 和 last_pickup_center 分别是第一次、最近一次拿起前的物体中心（m），未知为 None。
robot.grasp(target, arm=None, *, pitch=None, yaw=None, wait=True)
  传跟踪对象或已跟踪名称，省略 arm 时优先选目标同侧的空闲手。工具自动选方向、接近并夹持。仅在用户明确要求或物体有明确的抓取方向约束时指定 pitch、yaw。返回 .attached（物体 ID）、.holding、.opening、.attempts。抓稳后从跟踪对象的 .attached 读取持握手。物体仍在支撑面时先竖直提离，再横移或转动。
robot.goto(arm, target=None, *, by=None, pitch=None, yaw=None, roll=None, point="grip", path="auto", gentle=False, contact=False, initial=False, dry_run=False, wait=True)
  target 为 [x,y,z] 或跟踪对象，by 为相对位移（与 target 二选一）。角度为绝对值，省略则保持当前姿态；纯平移、提离或退手时不要改角度。initial=True 让指定手臂回到预设 Home 关节位，不传 target。归位或接近跟踪对象时不加 by、角度、point 或 path。point 取 grip（两指抓取点）、center（持物中心）、top（持物顶部），后两项需已绑定持物。path 取 auto、line、swing（by 与 line 按直线严格跟踪），gentle 减速。
  dry_run=True 只试算不中断，读 .feasible、.reason、.nearest、.clearance、.closest、.contact；实际移动读 .reached，规划失败会抛异常中止余下语句。受阻或回起始位无解时，在同一次 python 中先 dry_run=True 试算中转/退离位，挑出 feasible=True 的方案直接执行，不必单独拆轮。
  contact=True 保持夹持竖直下放，原地不传 target，指定持物中心时用 point="center"，如 target=obj.last_pickup_center。只给位置，不加 by、角度、initial 或路径。试算只查路径。实动读 .stop_reason、.lowered_mm、.followed_mm，支持 python.monitor 调速。停下后结合新观测确认放稳再松爪。
robot.gripper(arm, opening, *, wait=True)
  夹持用 "close"（或 0），按阻力停爪。"open"（或 1）全开，中间数值指定开度。确认夹住指间唯一跟踪对象后绑定，松开后解除绑定。返回 .opening、.holding、.attached。

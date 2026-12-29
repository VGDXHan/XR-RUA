# 工位提示词与 Skill

在项目根目录运行 `./run.sh --prompts`。[常驻页](http://127.0.0.1:8765/)与[动态页](http://127.0.0.1:8765/conditional)共用磁盘源文件。修改在下一轮生效，在途请求保持原样。

## 主模型

- System 按顺序拼接[决策规则](common/rap.md)、[基础接口](common/03_station.md)、自动生成的 Skill 目录及本会话已读手册正文。目录只显示目录名、名称和描述。
- User 按顺序包含当前指令（含连续轮次）、历史（每轮代码紧跟执行结果），随后连续排列静态设备声明（`Robot Declarations`，本体、坐标与 TF 链见 [x1.txt](runtime/x1.txt)）和动态现场观测（`Observations`）。观测包含动态 TF、实测状态、跟踪对象、能力受限、在途动作、轮间告警与异常后实测变化，末尾逐张附上选用的相机原图、相机名与采样时间（默认仅 `head`，按需加腕相机）。一次性参考资料在观测之后单独标注。
- [三个原生工具](tools.json)分别是 python、finish、skill。工具参数由宿主声明，编辑文案时保留键名。
- python 可选 monitor，传 instruction 与 views，独立模型使用[监测提示词](runtime/monitor.txt)和相邻两份观测。仅本次调用的动作受监测，停止信号中断全部动作。
- 同一会话的对话和执行记录自动进入 `[History]`。历史压缩使用[独立提示词](compression/conversation.md)。
- [恢复复核](runtime/restore.txt)用当前候选对照上次现场，仅输出目标编号对应关系。没有运动工具，不占普通轮次。

## 按需读取

每个技能放在 `skills/<id>/`。SKILL.md 以两行元信息 name 和 description 开头，前后以 --- 分隔。正文描述任务和检查条件。目录中可放子目录、参考图、文本和数据文件。

1. `skill` 先传 `{"names":["cup","pour"]}` 批量读取技能。下一轮可见手册、文件目录以及当前任务有权限使用的对应接口。打开原会话时按已读 ID 重读源文件。
2. 需要时再传 `{"files":["cup/references/empty.png","cup/vessels.json"]}` 批量读取文件，也可在同一次调用中同时传 `names` 与 `files`（如追加新技能并读取已读或同批技能的文件）。只允许已读或同批读取技能目录内列出的常规文件，支持 PNG、JPEG、Markdown、TXT 和 JSON。内容仅在下一次正式请求中作为参考提供，不执行文件。
3. `references.json` 为物体别名及图注清单。每条写 target、names、image 和 caption。image 相对本技能目录。辅助辨认模型可独立取对应图片。只放可以发送给已配置模型的资料。容器标定仍放在 vessels.json，录制仍放在 recordings/。

新目标查找时用 target 指明身份，prompt 提供简短英文视觉类别。SAM3 只接收现场原图和分割提示。辅助模型根据[辨认规则](runtime/identify.txt)比对现场原图、同尺寸编号图与相关 Skill 参考图。无候选时优先简化类别，不能对未命中结果执行抓取或移动。

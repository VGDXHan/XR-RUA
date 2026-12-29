# 在另一台 X1 上部署

适用于 Ubuntu 24.04 x86_64 工作站、Python 3.12、支持 BF16 的 NVIDIA GPU 和 X2Robot X1 SDK 1.0.9。工作站运行桌面、视觉、ROS 2 Jazzy 和 MoveIt 2。机器人沿用厂家的 SDK 服务和 ROS 2 反馈容器。其他本体需要适配驱动、话题与机器人模型。

## 准备文件

- 安装系统依赖。工作站需要有图形桌面和与 PyTorch 匹配的 NVIDIA 驱动。
- 从厂家取得 x2robot 1.0.9 的 Python wheel。模型侧准备与 Fast-RUA 配套的 SAM3 源码，目录下应有 `sam3/model_builder.py` 和分词资源。按各自许可获取 SAM3 和 LingBot-Depth v0.5 ViT-L 权重，分别放到 `weights/sam3/sam3.pt` 和 `weights/lingbot-depth/model.pt`。也可以在本地配置里指定其他位置。
- 使用自己的 SSH 配置，核验机器人主机指纹并配置密钥登录。账户需能在机器人上执行 SDK 容器的 `docker exec`。相机与关节订阅使用该容器中 PID 1 的 ROS 环境。SDK 地址与 SSH 别名必须指向同一台 X1。

在解压后的项目根目录操作，目录路径请避免空格。

```bash
sudo apt install build-essential python3.12-venv python3-yaml curl gnupg ca-certificates openssh-client libgl1 libegl1 libxkbcommon-x11-0 libxcb-xinerama0
cp robot.example.sh robot.local.sh
```

编辑 `robot.local.sh`。填入 SDK wheel、SAM3 源码的绝对路径、SSH 别名、SDK 地址与端口、容器名称及本机唯一的设备标识。不同机器人使用不同的 `RUA_DEVICE_ID`，避免混用持物记录。配置文件只在本地使用。

## 安装和检查

```bash
./deploy.sh
```

脚本在项目内建立 Python 环境，下载并解包 ROS 2 和 MoveIt 依赖，编译运动学、接口、规划器与地图程序，最后执行本地测试。不会连接机器人。SDK 仅安装客户端 wheel，依赖由 requirements.txt 单独提供。确认安装输出中有 `CUDA True`。如需更换 CUDA 版本，请在项目虚拟环境中安装相互匹配的 torch 和 torchvision。

请先核对 [标定参数](docs/标定参数.md)。随包的夹爪网格、辅助爪、相机安装位姿、夹距映射及摇酒轨迹是示例设备的数据。按实际机械配置核对并更新 `assets/calibration/` 与 `x1_rua/l0/aperture.py`，修改后执行 `native/build.sh`。不要直接在不同的夹具上回放示例轨迹。

```bash
./run.sh --preflight
```

这一步会连接真机，只读采集反馈和相机画面。按 [预检说明](README.md#实机只读预检) 检查反馈、投影和深度，确认标定与现场一致后再授权动作。预检不验证动作可行性。

## 工作台

```bash
./set-api-key.sh gpt
./run.sh
```

使用 GLM 时改用 `./set-api-key.sh glm` 并在本地配置中设置 `export RUA_MODEL=glm-5.3-flash`。请确认账号有对应模型权限。工作台会自动连接设备，发送任务后模型可下发动作。先用“描述桌面，不要移动”核对观测。

模型请求会把任务文本和现场画面发送给所选服务商。请按现场授权使用。不要转发部署后的工作目录，里面会产生密钥、配置、会话、照片和日志。随包保留透明杯、倾倒和摇酒手册。离线照片演示需自行提供三路图片。

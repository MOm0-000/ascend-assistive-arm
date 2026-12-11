# 老有“昇”助：语音引导机械臂分拣

基于香橙派 AIpro / 昇腾平台的比赛项目整理版。通过科大讯飞语音识别和火山引擎 Ark 提取物品名称，使用 YOLOv8 检测目标，再调用 ROS2 逆运动学服务控制 DOFBOT 机械臂。

本仓库保留原集成程序并修复已确认的代码问题。当前属于实验原型；没有本次实机抓取、NPU 性能或识别准确率验收结果。原文档中的“生产就绪”“30ms”“准确率 >95%”不作为本仓库结论。

## 工作流程

```text
语音 → 讯飞 IAT → Ark 物品提取 → YOLOv8 检测 → 目标匹配
                                               ↓
                             经验坐标映射 → ROS2 IK → 机械臂分拣
```

默认模式仅进行视觉检测。`once` 和 `continuous` 模式会初始化并控制机械臂。

## 目录

```text
voice_guided_robot_system.py   集成入口及原有控制流程
system_config.py              项目相对路径、物品别名、分拣位置
voice_input.py                讯飞 IAT 单次录音
intent.py                     Ark 调用及 JSON 结果解析
config/                       偏移配置示例；实机 offset.txt 不入 Git
models/                       本地模型及资源说明；权重不入 Git
ros2_ws/src/dofbot_info/       Kinemarics.srv 接口
ros2_ws/src/dofbot_moveit/     逆运动学服务、URDF、网格
third_party/                  MindYOLO 后处理及其 Apache 2.0 许可证
tests/                        无摄像头、无云服务的回归测试
docs/REVIEW.md                版本取舍、修复与已知限制
```

本地目录还可能有 `local/`（厂商驱动）及 `TRASH/`（历史资料）；二者均被 Git 忽略。不要将整个原目录直接拖入 GitHub 网页上传，网页上传不会应用 `.gitignore`。

## 仅视觉检测

CPU 运行使用 Ultralytics；不需要 ROS2、MindSpore、麦克风或云服务账号。建议 Python 3.10，在仓库根目录执行：

```bash
git clone https://github.com/MOm0-000/ascend-assistive-arm.git
cd ascend-assistive-arm
python -m venv .venv
# Linux:
source .venv/bin/activate
# Windows PowerShell 改用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python voice_guided_robot_system.py --mode vision_only --device cpu
```

优先使用 `models/yolov8s.pt`。若不存在，原有 Ultralytics 加载逻辑会下载标准 `yolov8s.pt`，首次运行需要联网。指定其他文件可用 `--model-pt /path/to/model.pt`。本程序类别表按 COCO 80 类解释，不适用于自定义类别顺序的权重。

摄像头可用 `--camera 1` 更换。检测图片保存到 `runs/detection_result.jpg`。自动匹配仅从已有分拣位置的类别中选择最高置信度目标，不会自动遍历全部物体。

## 机械臂部署

机械臂模式按 Ubuntu 22.04、ROS2 Humble 和系统 Python 3.10 配置。安装方法见 [ROS2 官方文档](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)。Windows 仅用于视觉调试，不提供真实机械臂部署保证。

先安装 ROS2、colcon、rosdep，并准备厂商 DOFBOT I2C 驱动和 ARM64 运动学库。后者不随 Git 分发，放置说明见 [运动学库说明](ros2_ws/src/dofbot_moveit/lib/README.md)。本地整理目录已保留原来的文件。

```bash
source /opt/ros/humble/setup.bash
sudo apt install ros-humble-kdl-parser liborocos-kdl-dev python3-smbus
# 原本地驱动使用 I2C 总线 7；仅在对应板卡上安装。
# 本地目录存在时可执行：python3 -m pip install ./local/arm_driver
rosdep install --from-paths ros2_ws/src --ignore-src -r -y
cd ros2_ws
colcon build
source install/setup.bash
ros2 run dofbot_moveit dofbot_server
```

另一终端在仓库根目录执行：

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
# 新设备需先校准；下面只复制历史参数示例，不能证明已校准。
cp config/offset.example.txt config/offset.txt
python3 voice_guided_robot_system.py --mode once --device cpu --target 杯子
```

`offset.txt` 首行为 y 偏移，次行为 x 偏移，单位为米。坐标转换沿用原项目固定 640×480 图像的经验公式，没有使用 `dp.bin` 透视矩阵。更换摄像头位置、观察姿态或桌面后必须重新验证映射和分拣位置。

当前可匹配苹果、香蕉、橘子/橙子、杯子/水杯、瓶子；苹果与香蕉共用原代码第一分拣区，共计四个区域。修改 `system_config.py` 可调整别名及分拣位置。模型本身是 COCO 通用检测模型。

## 语音模式

```bash
python -m pip install -r requirements-voice.txt
# Ubuntu 的 PyAudio 构建可能还需要 portaudio19-dev。
cp .env.example .env
# 填入自己的密钥和账号可用的 ARK_MODEL，然后在 Bash 加载：
set -a
source .env
set +a
python voice_guided_robot_system.py --mode once
```

PowerShell 可直接设置 `$env:XFYUN_APP_ID`、`$env:XFYUN_API_KEY`、`$env:XFYUN_API_SECRET`、`$env:ARK_API_KEY` 和 `$env:ARK_MODEL`。程序从进程环境读取凭据，不自动读取 `.env`。SDK 参考 [火山引擎官方 Python SDK](https://github.com/volcengine/volcengine-python-sdk)。原项目写死的旧密钥已移除；若仍有效，应在服务商控制台撤销。

`--mode continuous` 持续运行，Ctrl+C 退出。`--no-voice` 跳过语音并自动选择目标；`--no-llm` 将语音识别文本直接作为物品名称，需说出如“杯子”的名称。`--target 杯子` 同时跳过语音和 LLM。单次流程仅取 LLM 返回的第一个目标。

## 昇腾 NPU

`--device npu --model-mindir /path/to/yolov8s_coco.mindir` 启用原 MindSpore 推理路径；`auto` 优先尝试 NPU，然后 CUDA、CPU。需自行安装匹配板卡和驱动的 CANN / MindSpore，不要在普通 PC 上用 pip 随意替换板卡环境。

原命令记录显示曾使用 MindSpore 2.5.0 / Python 3.9 / CANN 8.0.RC3，但不能据此推断它与 Humble Python 3.10 可在同一解释器工作。NPU 加载采用官方 [`mindspore.load`](https://www.mindspore.cn/docs/en/r2.5.0/api_python/mindspore/mindspore.load.html) 接口；YOLOv8 输出按无 objectness 格式后处理。模型来源及哈希见 [模型说明](models/README.md)。本次未连接昇腾硬件执行验证。

## 验证与上传

```bash
python -m unittest discover -s tests -v
python voice_guided_robot_system.py --help
git status --short
git diff --cached --stat
```

仓库默认分支为 `main`：[MOm0-000/ascend-assistive-arm](https://github.com/MOm0-000/ascend-assistive-arm)。

模型、设备二进制、真实配置、缓存、旧材料及原 Git 历史均通过 `.gitignore` 排除。第三方来源与许可证现状见 [THIRD_PARTY.md](THIRD_PARTY.md)；尚未替项目作者选择统一开源许可证。

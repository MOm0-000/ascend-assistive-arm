# 第三方来源与许可

- `third_party/mindyolo_metrics.py`：复制自原项目附带的 MindYOLO 0.5.0 `mindyolo/utils/metrics.py`，保持原实现。其 Apache 2.0 许可证保存在 `third_party/MindYOLO-LICENSE`。上游项目：[MindYOLO](https://github.com/mindspore-ai/mindyolo)。
- `ros2_ws/src/dofbot_info`、`ros2_ws/src/dofbot_moveit`：来自原目录附带的 ROS2 DOFBOT 示例，原 README 指向 [Ascend DevKit](https://gitee.com/HUAWEI-ASCEND/ascend-devkit)。本次修改了运动学服务及构建路径，URDF、网格和接口保持来源。原包的 license 字段仍是待填写状态；本次没有自行赋予开源许可证。
- `local/arm_driver`：本地保留 Yahboom Team 的 Arm_Lib 0.0.5 驱动（I2C 总线 7），不纳入 Git。原项目未附明确许可证，应从设备供应商获取适用版本和授权。
- 本地 `.pt`、`.mindir`、`.so` 文件：不纳入 Git；不得将某个源码组件的许可证直接视为所有模型及二进制文件的授权。
- Ultralytics、MindSpore、ROS2、讯飞和火山引擎 SDK 由使用者另外安装，按其各自条款使用。

本次未添加统一 `LICENSE`，项目作者需根据代码、模型和比赛团队的实际权属确定许可。GitHub 展示源码与授予开源使用许可是不同事项。

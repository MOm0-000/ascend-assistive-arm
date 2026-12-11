# 厂商运动学库

此目录需要目标板卡适用的 `libdofbot_kinemarics.so`。本地整理版已保留原 ARM64 文件；Git 与源码 ZIP 不包含此二进制。

新设备请从 DOFBOT / 原 Ascend DevKit 示例供应方获取匹配系统的库，再放到此目录。不要在 Windows 或 x86 Linux 上直接使用 ARM64 库。构建会明确提示文件缺失。

原文件 SHA256：由模型资源说明统一记录。其运行时依赖也需要在目标 Linux 上安装；可用 `ldd libdofbot_kinemarics.so` 检查。

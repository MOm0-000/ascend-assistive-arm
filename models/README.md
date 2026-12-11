# 本地模型与二进制资源

权重与设备库保留在本地，不加入 Git 或源码 ZIP。换设备时须核对后端、架构及原供应方授权。

| 文件 | 大小（字节） | SHA256 |
| --- | ---: | --- |
| `models/yolov8s.pt` | 22588772 | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` |
| `models/yolov8s_coco.mindir` | 23681455 | `49682ba1fd0eca0a2b72c1dbe8021992f69832b5c2000565d84d0daa0d699b8d` |
| `ros2_ws/src/dofbot_moveit/lib/libdofbot_kinemarics.so` | 66984 | `5c430e04922e2bdd55647b2ab709e66bd2329d6b182d4ba6ef1019d190aa3d18` |

`.pt` 供 Ultralytics CPU/CUDA 使用；本地文件来自原集成目录。缺失时程序会尝试自动下载标准 yolov8s.pt（需要联网）。

`.mindir` 来自原 MindYOLO 导出。模型架构按本地 YOLOv8Head 实现解释为 `(batch, boxes, 4 + 80)`，坐标为 xywh，后 80 项为类别置信度，没有独立 objectness。输出含多个张量时取首个预测张量。不能直接使用 YOLOv5 OM 或其他导出格式替代。

重新导出请使用 [MindYOLO](https://github.com/mindspore-ai/mindyolo) 中对应 YOLOv8 配置与匹配版本的 MindSpore；原完整训练工程及 ckpt 仍在本地 TRASH 中。本次未在昇腾硬件核对二进制输出。

标准模型的上游版本可能变化；自动下载不保证与上述本地权重哈希一致。

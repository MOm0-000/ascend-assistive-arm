"""主程序实际使用的路径、物品别名和分拣位置。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

OBJECT_MAPPING = {
    "苹果": "apple",
    "香蕉": "banana",
    "橘子": "orange",
    "橙子": "orange",
    "杯子": "cup",
    "水杯": "cup",
    "瓶子": "bottle",
}

# 原代码第一分拣区键为 banana，文档写 apple；保留二者并共用该区域。
# 这些关节角来自原项目，重新安装机械臂后必须实机核对。
SORTING_POSITIONS = {
    "apple": [45, 50, 20, 60, 265],
    "banana": [45, 50, 20, 60, 265],
    "orange": [27, 75, 0, 50, 265],
    "cup": [147, 75, 0, 50, 265],
    "bottle": [133, 50, 20, 60, 265],
}


def default_config():
    return {
        "model_path_mindir": str(ROOT / "models/yolov8s_coco.mindir"),
        "model_path_pt": str(ROOT / "models/yolov8s.pt"),
        "offset_path": str(ROOT / "config/offset.txt"),
        "camera_id": 0,
        "device": "auto",
        "enable_robot": False,
    }

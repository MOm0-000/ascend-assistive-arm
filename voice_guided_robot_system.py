#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视觉引导机械臂抓取系统 - 主控程序
整合: 语音识别 → LLM语义解析 → YOLOv8视觉感知 → 目标匹配 → 机械臂执行
"""

import os
import time
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

# ==================== 配置日志 ====================
logging.basicConfig(
   level=logging.INFO,
   format='%(asctime)s [%(levelname)s] %(message)s',
   datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 可选推理框架只在选中的后端加载，CPU 模式无需 MindSpore。
import importlib.util
import math
from system_config import OBJECT_MAPPING, SORTING_POSITIONS, default_config

MINDSPORE_AVAILABLE = importlib.util.find_spec("mindspore") is not None
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

# ROS2相关导入
try:
    import rclpy
    from dofbot_info.srv import Kinemarics
    import Arm_Lib
    ROS2_AVAILABLE = True
    logger.info("✅ ROS2模块已安装 (支持机械臂控制)")
except ImportError:
    ROS2_AVAILABLE = False
    logger.warning("⚠️ ROS2模块未安装,机械臂功能将被禁用")


# ==================== COCO类别名称 ====================
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


# ==================== 视觉感知模块 ====================
class VisionPerception:
    """视觉感知模块 - 优先NPU,自动降级CPU"""
    
    def __init__(self, model_path_mindir: str = None, model_path_pt: str = None, 
                 config_path: str = None, img_size: int = 640, device: str = "auto"):
        """
        初始化视觉感知模块 - 智能选择最优推理后端
        
        Args:
            model_path_mindir: MindIR模型路径(.mindir) - 用于NPU
            model_path_pt: PyTorch模型路径(.pt) - 用于CPU/GPU
            config_path: 配置文件路径
            img_size: 推理图像尺寸
            device: 设备类型("auto", "npu", "cpu", "cuda")
        """
        self.img_size = img_size
        self.conf_thres = 0.5  # 置信度阈值
        self.iou_thres = 0.65   # NMS IoU阈值
        self.use_mindspore = False
        self.use_torch = False
        self.backend_name = "Unknown"
        
        logger.info("="*60)
        logger.info("🔄 初始化视觉感知模块")
        logger.info("="*60)
        
        # 策略: 优先NPU → GPU → CPU
        if device == "auto":
            device = self._auto_select_device()
        
        logger.info(f"📍 目标设备: {device}")
        
        # 1️⃣ 优先尝试NPU (MindSpore + 昇腾310B)
        if device == "npu" and MINDSPORE_AVAILABLE:
            if self._try_load_npu(model_path_mindir, img_size):
                return
        
        # 2️⃣ 降级: GPU (PyTorch + CUDA)
        if device == "cuda" and TORCH_AVAILABLE:
            if self._try_load_gpu(model_path_pt):
                return
        
        # 3️⃣ 最后降级: CPU (PyTorch)
        if TORCH_AVAILABLE:
            if self._try_load_cpu(model_path_pt):
                return
        
        # 4️⃣ 都失败则报错
        raise RuntimeError(
            "❌ 无可用推理后端!\n"
            "请安装以下之一:\n"
            "  - NPU: pip install mindspore (需昇腾驱动)\n"
            "  - CPU/GPU: pip install ultralytics torch"
        )
    
    def _auto_select_device(self) -> str:
        """自动选择最优设备"""
        # 检测NPU
        if MINDSPORE_AVAILABLE:
            try:
                import subprocess
                result = subprocess.run(['npu-smi', 'info'], 
                                       capture_output=True, timeout=2)
                if result.returncode == 0:
                    logger.info("✅ 检测到昇腾NPU")
                    return "npu"
            except:
                pass
        
        # 检测GPU
        if TORCH_AVAILABLE:
            try:
                import torch
                if torch.cuda.is_available():
                    logger.info(f"✅ 检测到CUDA GPU: {torch.cuda.get_device_name(0)}")
                    return "cuda"
            except:
                pass
        
        # 默认CPU
        logger.info("ℹ️ 使用CPU模式")
        return "cpu"
    
    def _try_load_npu(self, model_path: str, img_size: int) -> bool:
        """尝试加载NPU模型"""
        try:
            logger.info("🚀 尝试加载NPU模型...")
            
            if not model_path or not os.path.exists(model_path):
                logger.warning(f"⚠️ NPU模型文件不存在: {model_path}")
                return False
            
            import mindspore as ms
            from mindspore import Tensor
            from third_party.mindyolo_metrics import non_max_suppression, scale_coords
            self.ms = ms
            self.Tensor = Tensor
            self.non_max_suppression = non_max_suppression
            self.scale_coords = scale_coords

            # 设置Ascend上下文
            ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend", device_id=0)
            ms.set_recursion_limit(2000)
            
            # 加载MindIR模型
            graph = ms.load(model_path)
            self.network = ms.nn.GraphCell(graph)
            
            # 预热编译
            dummy = Tensor(np.ones((1, 3, img_size, img_size)), ms.float32)
            _ = self.network(dummy)
            
            self.use_mindspore = True
            self.backend_name = "NPU (Ascend 310B)"
            logger.info("✅ NPU模型加载成功! (昇腾310B)")
            logger.info(f"   模型路径: {model_path}")
            return True
            
        except Exception as e:
            logger.warning(f"⚠️ NPU加载失败: {e}")
            logger.info("   将尝试降级到CPU模式...")
            return False
    
    def _try_load_gpu(self, model_path: str) -> bool:
        """尝试加载GPU模型"""
        try:
            logger.info("🚀 尝试加载GPU模型...")
            from ultralytics import YOLO
            import torch
            
            if not torch.cuda.is_available():
                logger.warning("⚠️ CUDA不可用")
                return False
            
            # 加载YOLOv8模型
            if model_path and os.path.exists(model_path):
                self.model = YOLO(model_path)
            else:
                logger.info("   使用预训练模型 (自动下载yolov8s.pt)")
                self.model = YOLO('yolov8s.pt')
            
            self.model.to('cuda')
            
            self.use_torch = True
            self.backend_name = f"GPU ({torch.cuda.get_device_name(0)})"
            logger.info("✅ GPU模型加载成功!")
            return True
            
        except Exception as e:
            logger.warning(f"⚠️ GPU加载失败: {e}")
            return False
    
    def _try_load_cpu(self, model_path: str) -> bool:
        """尝试加载CPU模型"""
        try:
            logger.info("🚀 加载CPU模型...")
            from ultralytics import YOLO
            
            # 加载YOLOv8模型
            if model_path and os.path.exists(model_path):
                self.model = YOLO(model_path)
            else:
                logger.info("   使用预训练模型 (自动下载yolov8s.pt)")
                self.model = YOLO('yolov8s.pt')
            
            self.model.to('cpu')
            
            self.use_torch = True
            self.backend_name = "CPU"
            logger.info("✅ CPU模型加载成功!")
            return True
            
        except Exception as e:
            logger.error(f"❌ CPU加载失败: {e}")
            return False
    
    def detect(self, img: np.ndarray) -> Dict:
        """执行目标检测 - 自动选择后端"""
        if self.use_torch:
            return self._detect_torch(img)
        elif self.use_mindspore:
            return self._detect_mindspore(img)
        else:
            raise RuntimeError("无可用检测后端")
    
    def _detect_torch(self, img: np.ndarray) -> Dict:
        """
        PyTorch/Ultralytics YOLO检测
        
        Args:
            img: BGR格式的输入图像
            
        Returns:
            检测结果字典
        """
        t0 = time.time()
        
        # Ultralytics YOLO推理
        results = self.model(img, conf=self.conf_thres, iou=self.iou_thres, verbose=False)
        result = results[0]  # 第一张图
        
        infer_time = time.time() - t0
        logger.info(f"⏱️ 推理耗时: {infer_time*1000:.1f}ms ({self.backend_name})")
        
        # 解析结果
        detections = []
        boxes = result.boxes
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            # 计算中心点
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            detections.append({
                "class_id": cls_id,
                "class_name": COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else "unknown",
                "confidence": conf,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "center": (cx, cy)
            })
        
        logger.info(f"👁️ 检测到 {len(detections)} 个物体")
        return {"detections": detections}
    
    def _detect_mindspore(self, img: np.ndarray) -> Dict:
        """
        MindSpore检测(备用)
        
        Args:
            img: BGR格式的输入图像
            
        Returns:
            检测结果字典
        """
        h_ori, w_ori = img.shape[:2]
        # 1. 图像预处理
        r = self.img_size / max(h_ori, w_ori)
        if r != 1:
            interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
            img_resized = cv2.resize(img, (int(w_ori * r), int(h_ori * r)), interpolation=interp)
        else:
            img_resized = img.copy()
        
        # Padding到640x640
        h, w = img_resized.shape[:2]
        dh, dw = self.img_size - h, self.img_size - w
        img_resized = cv2.copyMakeBorder(
            img_resized, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # 转换为Tensor (NCHW, RGB, [0,1])
        img_tensor = img_resized[:, :, ::-1].transpose(2, 0, 1) / 255.0
        img_tensor = self.Tensor(img_tensor[None], self.ms.float32)
        
        # 2. NPU推理
        t0 = time.time()
        out = self.network(img_tensor)
        infer_time = time.time() - t0
        
        # 3. NMS后处理
        # 本项目 MindYOLO YOLOv8 导出返回 (prediction, raw_heads)。
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = out.asnumpy()
        t1 = time.time()
        out = self.non_max_suppression(out, conf_thres=self.conf_thres,
                                       iou_thres=self.iou_thres, conf_free=True, need_nms=True)
        nms_time = time.time() - t1
        
        logger.info(f"⏱️ 推理耗时: {infer_time*1000:.1f}ms | NMS: {nms_time*1000:.1f}ms")
        
        # 4. 解析结果
        detections = []
        for pred in out:
            if len(pred) == 0:
                continue
            
            # 坐标映射回原图
            predn = np.copy(pred)
            self.scale_coords(img_tensor.shape[2:], predn[:, :4], (h_ori, w_ori))
            
            for det in predn:
                x1, y1, x2, y2, conf, cls_id = det
                cls_id = int(cls_id)
                
                # 计算中心点
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                detections.append({
                    "class_id": cls_id,
                    "class_name": COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else "unknown",
                    "confidence": float(conf),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "center": (cx, cy)
                })
        
        logger.info(f"👁️ 检测到 {len(detections)} 个物体")
        return {"detections": detections}


# ==================== 决策层模块 ====================
class DecisionLayer:
    """决策层 - 负责目标匹配和任务生成"""
    
    @staticmethod
    def match_target(voice_target: str, visual_detections: List[Dict]) -> Optional[Dict]:
        """
        匹配语音目标与视觉检测结果
        
        Args:
            voice_target: 语音提取的中文目标(如"水杯")
            visual_detections: 视觉检测结果列表
            
        Returns:
            匹配成功返回最佳目标,失败返回None
        """
        # 1. 中英文映射
        if not voice_target:
            candidates = [det for det in visual_detections if det["class_name"] in SORTING_POSITIONS]
            return max(candidates, key=lambda det: det["confidence"], default=None)

        english_target = OBJECT_MAPPING.get(voice_target, voice_target)
        if english_target not in SORTING_POSITIONS:
            logger.warning(f"⚠️ 未找到'{voice_target}'的英文映射")
            return None
        
        logger.info(f"🔍 匹配目标: {voice_target} → {english_target}")
        
        # 2. 在检测结果中查找
        candidates = [
            det for det in visual_detections 
            if det["class_name"] == english_target
        ]
        
        if not candidates:
            logger.warning(f"❌ 未检测到目标物体: {english_target}")
            return None
        
        # 3. 选择最高置信度的目标
        best_match = max(candidates, key=lambda x: x["confidence"])
        logger.info(f"✅ 匹配成功: {best_match['class_name']} (置信度: {best_match['confidence']:.2%})")
        
        return best_match


# ==================== 坐标映射模块 ====================
class CoordinateMapper:
    """坐标映射模块 - 像素坐标转机械臂基坐标"""
    
    def __init__(self, offset_path: str):
        """
        初始化坐标映射
        
        Args:
            offset_path: offset.txt文件路径
        """
        # 读取偏移量
        with open(offset_path, 'r') as f:
            self.y_offset = float(f.readline().strip())
            self.x_offset = float(f.readline().strip())
        
        logger.info(f"📐 坐标偏移: x={self.x_offset}, y={self.y_offset}")
        
    
    def pixel_to_robot_base(self, pixel_x: int, pixel_y: int) -> Tuple[float, float]:
        """
        像素坐标转机械臂基坐标
        
        Args:
            pixel_x, pixel_y: 像素坐标
            
        Returns:
            (x, y) 机械臂基坐标系下的坐标
        """
        # 参考garbage_identify.py的转换公式
        a = round(((pixel_x - 320) / 4000), 5)
        b = round(((480 - pixel_y) / 3000) * 0.8 + 0.19, 5)
        
        # 应用偏移补偿
        x = a + self.x_offset
        y = b + self.y_offset
        
        logger.info(f"📍 坐标映射: 像素({pixel_x}, {pixel_y}) → 机械臂({x:.4f}, {y:.4f})")
        return (x, y)


# ==================== 机械臂执行模块 ====================
class RobotArmController:
    """机械臂执行模块 - ROS2服务调用 + 逆运动学"""
    
    def __init__(self):
        """初始化机械臂控制器"""
        logger.info("🔧 正在初始化机械臂控制器...")
        self.owns_ros_context = False
        
        if not ROS2_AVAILABLE:
            logger.error("❌ ROS2不可用,机械臂控制器初始化失败")
            logger.info("💡 请检查 ROS2 环境和厂商 Arm_Lib 驱动，见 README.md")
            self.node = None
            self.client = None
            self.arm = None
            return
        
        try:
            # 检查ROS2是否已初始化(参考garbage_identify.py line 30)
            if not rclpy.ok():
                rclpy.init()
                self.owns_ros_context = True
                logger.info("🔧 ROS2初始化完成")
            
            self.node = rclpy.create_node("voice_robot_controller")
            logger.info("✅ ROS2节点创建成功")
            
            self.client = self.node.create_client(Kinemarics, "trial_service")
            logger.info("✅ 逆运动学服务客户端创建成功")
            
            self.arm = Arm_Lib.Arm_Device()
            logger.info("✅ 机械臂设备连接成功")
            
            logger.info("✅ 机械臂控制器初始化完成")
        except Exception as e:
            logger.error(f"❌ 机械臂初始化失败: {e}")
            import traceback
            traceback.print_exc()
            self.node = None
            self.client = None
            self.arm = None
    
    def inverse_kinematics(self, x: float, y: float, z: float = 0.0) -> List[float]:
        """
        调用ROS2逆运动学服务
        
        Args:
            x, y, z: 目标位姿(基坐标系)
            
        Returns:
            关节角度列表 [j1, j2, j3, j4, j5]
        """
        if not ROS2_AVAILABLE or not self.client:
            logger.warning("⚠️ ROS2不可用,返回默认关节角")
            return None
        
        try:
            logger.info(f"🔧 [步骤6.1] 等待逆运动学服务 'trial_service'...")
            logger.info(f"   目标坐标: x={x:.4f}, y={y:.4f}, z={z:.4f}")
            
            service_ready = self.client.wait_for_service(timeout_sec=5.0)
            if not service_ready:
                logger.error("❌ [失败] 逆运动学服务超时(5秒内未响应)")
                logger.error("💡 调试步骤:")
                logger.error("   1. 检查ROS2服务: ros2 service list | grep trial_service")
                logger.error("   2. 检查ROS2环境: echo $ROS_DOMAIN_ID")
                logger.error("   3. 重启服务: ros2 run dofbot_moveit dofbot_server")
                return None
            
            logger.info("✅ [步骤6.2] 逆运动学服务已就绪")
            
            request = Kinemarics.Request()
            request.tar_x = x
            request.tar_y = y
            request.tar_z = z
            request.kin_name = "ik"
            
            logger.info(f"📝 [步骤6.3] 发送逆运动学请求: ({x:.3f}, {y:.3f}, {z:.3f})")
            logger.info(f"   等待服务响应(最多5秒)...")
            
            future = self.client.call_async(request)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
            
            if not future.done():
                logger.error("❌ [步骤6.4] 服务调用超时(未在5秒内完成)")
                logger.error("💡 可能原因:")
                logger.error("   - 目标坐标超出机械臂工作空间")
                logger.error("   - 逆运动学求解器卡死")
                logger.error("   - ROS2网络通信异常")
                return None
            
            logger.info("✅ [步骤6.4] 服务调用完成,获取响应...")
            response = future.result()
            
            if response:
                joints = [
                    response.joint1,
                    response.joint2,
                    response.joint3,
                    response.joint4,
                    response.joint5
                ]
                
                logger.info(f"📊 [步骤6.5] 原始关节角: {joints}")
                
                # 角度调整(参考garbage_identify.py)
                if joints[2] < 0:
                    logger.info(f"⚙️ 关节角调整: joint3={joints[2]} < 0, 应用补偿")
                    joints[1] += joints[2] / 2
                    joints[3] += joints[2] * 3 / 4
                    joints[2] = 0
                
                logger.info(f"✅ [步骤6.6] 逆运动学解算成功: ({x:.3f}, {y:.3f}, {z:.3f}) → {joints}")
                return joints
            else:
                logger.error("❌ [失败] 逆运动学服务返回空响应")
                logger.error("💡 请检查ROS2服务实现是否正常")
                return None
        except Exception as e:
            logger.error(f"❌ [异常] 逆运动学调用失败: {e}")
            logger.error("💡 异常详情:")
            import traceback
            traceback.print_exc()
            return None
    
    def grasp_and_place(self, joints: List[float], target_class: str, xy_init=(90, 135)):
        """
        执行抓取+分拣动作
        
        Args:
            joints: 目标关节角度
            target_class: system_config.py 中具有分拣位置的类别
            xy_init: 初始位置
        """
        if not ROS2_AVAILABLE or not self.arm:
            raise RuntimeError("机械臂设备未初始化")
        if target_class not in SORTING_POSITIONS:
            raise ValueError(f"未配置分拣位置: {target_class}")
        # IK 是外部服务；拒绝非有限值和驱动不能接受的关节角。
        if len(joints) != 5 or any(not math.isfinite(v) or not 0 <= v <= limit
                                   for v, limit in zip(joints, (180, 180, 180, 180, 270))):
            raise ValueError(f"无效的逆运动学关节角: {joints}")

        logger.info(f"🤖 [步骤6.7] 开始执行抓取动作: {target_class}")
        logger.info(f"   目标关节角: {joints}")
        
        try:
            # 蜂鸣器提示
            logger.info("🔔 [动作1] 蜂鸣器提示...")
            self.arm.Arm_Buzzer_On(1)
            time.sleep(0.5)
        
            grap_joint = 170  # 夹爪闭合角度
            
            # 1. 移动到目标上方
            joints_up = [joints[0], 80, 50, 50, 265, 30]
            logger.info(f"📍 [动作2] 移动到目标上方: {joints_up}")
            self.arm.Arm_serial_servo_write6_array(joints_up, 1000)
            time.sleep(1)
            
            # 2. 松开夹爪
            logger.info("✋ [动作3] 松开夹爪...")
            self.arm.Arm_serial_servo_write(6, 0, 500)
            time.sleep(0.5)
            
            # 3. 移动到目标位置
            joints_target = [joints[0], joints[1], joints[2], joints[3], 265, 30]
            logger.info(f"🎯 [动作4] 移动到抓取位置: {joints_target}")
            self.arm.Arm_serial_servo_write6_array(joints_target, 500)
            time.sleep(0.5)
            
            # 4. 夹紧
            logger.info(f"🤏 [动作5] 夹爪闭合(角度={grap_joint})...")
            self.arm.Arm_serial_servo_write(6, grap_joint, 1000)
            time.sleep(1)
            
            # 5. 抬起
            logger.info("⬆️ [动作6] 抬起物体...")
            time.sleep(1)
            self.arm.Arm_serial_servo_write6_array(joints_up[:-1] + [grap_joint], 1900)
            time.sleep(1.9)
            
            # 6. 移动到分拣位置
            if target_class in SORTING_POSITIONS:
                sorting_joints = SORTING_POSITIONS[target_class] + [grap_joint]
                logger.info(f"📦 [动作7] 移动到分拣位置: {target_class} → {sorting_joints}")
                self.arm.Arm_serial_servo_write6_array(sorting_joints, 2000)
                time.sleep(2)
                
                # 7. 释放物体
                logger.info("🎁 [动作8] 释放物体...")
                self.arm.Arm_serial_servo_write(6, 30, 500)
                time.sleep(0.5)
            else:
                logger.warning(f"⚠️ 未找到{target_class}的分拣位置,放回初始位置")
            
            # 8. 返回初始位置
            joints_init = [xy_init[0], xy_init[1], 0, 0, 90, 30]
            logger.info(f"🔙 [动作9] 返回初始位置: {joints_init}")
            self.arm.Arm_serial_servo_write6_array(joints_init, 1000)
            time.sleep(1)
            
            logger.info("✅ [步骤6完成] 抓取动作执行成功")
            
        except Exception as e:
            logger.error(f"❌ [机械臂动作异常] {e}")
            import traceback
            traceback.print_exc()
            raise


# ==================== 主系统 ====================
class VoiceGuidedRobotSystem:
    """语音引导机械臂系统 - 主控类"""
    
    def __init__(self, config: Dict):
        """
        初始化系统
        
        Args:
            config: 配置字典 {
                "model_path": YOLOv8模型路径,
                "offset_path": offset.txt路径,
                "camera_id": 摄像头ID
            }
        """
        logger.info("="*60)
        logger.info("🚀 启动视觉引导机械臂抓取系统")
        logger.info("="*60)
        
        # 1. 初始化视觉模块 - 优先NPU
        model_path_mindir = config.get("model_path_mindir")  # NPU模型
        model_path_pt = config.get("model_path_pt")  # CPU/GPU模型
        device = config.get("device", "auto")  # auto/npu/cpu/cuda
        
        self.cap = None
        self.robot = None
        self.vision = VisionPerception(
            model_path_mindir=model_path_mindir,
            model_path_pt=model_path_pt,
            config_path=None,
            img_size=640,
            device=device
        )
        
        # 2. 初始化坐标映射
        self.mapper = None
        self.robot = None
        if config.get("enable_robot", False):
            if not ROS2_AVAILABLE:
                raise RuntimeError("机械臂模式需要 ROS2、dofbot_info 和 Arm_Lib")
            self.mapper = CoordinateMapper(offset_path=config["offset_path"])
            self.robot = RobotArmController()
            if self.robot.arm is None:
                self.cleanup()
                raise RuntimeError("机械臂初始化失败")
        
        # 4. 打开摄像头
        self.camera_id = config.get("camera_id", 0)
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            self.cleanup()
            raise RuntimeError(f"❌ 无法打开摄像头 {self.camera_id}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        
        logger.info("✅ 系统初始化完成")
    
    def run_once(self, enable_voice=True, enable_llm=True, target_name=""):
        """执行一次完整的抓取流程"""
        logger.info("\n" + "="*60)
        logger.info("🎙️ 步骤1: 语音输入")
        logger.info("="*60)
        
        voice_text = ""
        # 指定目标时跳过云端语音流程。
        if target_name:
            enable_voice = enable_llm = False

        # 1. 语音识别(可选)
        if enable_voice:
            from voice_input import asr_recognize
            print("\n▶️ 请说出您的指令(如: 帮我拿苹果)...")
            try:
                voice_text = asr_recognize(max_duration=5.0, interval_sec=0.04)
                logger.info(f"📝 识别结果: {voice_text}")
            except Exception as e:
                logger.error(f"❌ 语音识别失败: {e}")
                return False
            if not voice_text.strip():
                logger.warning("未识别到语音，停止本次任务")
                return False
            if not enable_llm:
                target_name = voice_text.strip()

        # 2. LLM语义解析(可选)
        if enable_llm and voice_text:
            logger.info("\n" + "="*60)
            logger.info("🧠 步骤2: 语义解析")
            logger.info("="*60)
            
            try:
                from intent import target_objects
                target_list = target_objects(voice_text)
                if not target_list:
                    logger.warning("⚠️ 未识别到目标物品")
                    return False
                
                target_name = target_list[0]  # 取第一个目标
                logger.info(f"🎯 提取目标: {target_name}")
            except Exception as e:
                logger.error(f"❌ 语义解析失败: {e}")
                return False
        
        # 如果没有语音输入,直接检测已配置分拣位置的类别
        if not target_name:
            logger.info("ℹ️ 无语音输入,将检测所有目标类别: 苹果/香蕉/橘子/杯子/瓶子")
        
        # 3. 视觉感知
        logger.info("\n" + "="*60)
        logger.info("👁️ 步骤3: 视觉感知")
        logger.info("="*60)
        
        ret, frame = self.cap.read()
        if not ret:
            logger.error("❌ 摄像头读取失败")
            return False
        
        # 调整图像尺寸
        frame = cv2.resize(frame, (640, 480))
        
        # 执行检测
        result = self.vision.detect(frame)
        detections = result["detections"]
        
        # 可视化
        vis_img = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis_img, f"{det['class_name']} {det['confidence']:.2f}", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cx, cy = det["center"]
            cv2.circle(vis_img, (cx, cy), 5, (0, 0, 255), -1)
        
        # 保存检测结果图片(避免在无GUI环境显示)
        output_path = Path(__file__).resolve().parent / "runs" / "detection_result.jpg"
        output_path.parent.mkdir(exist_ok=True)
        # imwrite 在部分 Windows OpenCV 版本中不能处理中文路径。
        cv2.imencode(".jpg", vis_img)[1].tofile(output_path)
        logger.info(f"💾 检测结果已保存到: {output_path}")
        # cv2.imshow("Detection Result", vis_img)  # 在无GUI环境下禁用
        # cv2.waitKey(2000)
        
        # 4. 目标匹配
        logger.info("\n" + "="*60)
        logger.info("🔍 步骤4: 目标匹配")
        logger.info("="*60)
        
        matched_target = DecisionLayer.match_target(target_name, detections)
        if not matched_target:
            logger.warning(f"❌ 未找到目标物体: {target_name}")
            return False
        
        # 5. 坐标映射
        logger.info("\n" + "="*60)
        logger.info("📐 步骤5: 坐标映射")
        logger.info("="*60)
        
        if self.robot is None:
            logger.info("视觉检测完成，未启用机械臂")
            return True

        cx, cy = matched_target["center"]
        robot_x, robot_y = self.mapper.pixel_to_robot_base(cx, cy)
        
        # 6. 逆运动学+执行
        logger.info("\n" + "="*60)
        logger.info("🤖 步骤6: 机械臂执行 (如果此处卡住,请查看下方详细日志)")
        logger.info("="*60)
        
        if self.robot:
            logger.info(f"📍 目标坐标: ({robot_x:.4f}, {robot_y:.4f})")
            logger.info("🔧 开始调用逆运动学求解(ROS2服务)...")
            logger.info("💡 如果长时间无响应,请检查:")
            logger.info("   1. ROS2服务是否运行: ros2 service list")
            logger.info("   2. 机械臂串口连接: ls /dev/ttyUSB*")
            logger.info("   3. 目标坐标是否在工作空间内")
            logger.info("\n开始执行...\n")
            
            joints = self.robot.inverse_kinematics(robot_x, robot_y, z=0.0)
            if joints:
                logger.info(f"✅ 逆运动学求解成功: {joints}")
                
                # 传递target_class进行分拣
                english_target = OBJECT_MAPPING.get(target_name, matched_target["class_name"])
                logger.info(f"🎯 开始抓取: {target_name} ({english_target})")
                
                try:
                    self.robot.grasp_and_place(joints, target_class=english_target)
                    logger.info("✅ 任务完成!")
                    return True
                except Exception as e:
                    logger.error(f"❌ 机械臂执行失败: {e}")
                    import traceback
                    traceback.print_exc()
                    return False
            else:
                logger.error("❌ 逆运动学求解失败,关节角度为None")
                logger.info(f"💡 提示: 目标坐标({robot_x:.4f}, {robot_y:.4f})可能超出机械臂工作空间")
                return False
        else:
            logger.warning("⚠️ 机械臂不可用 (ROS2未安装或初始化失败)")
            logger.info(f"📍 目标坐标: ({robot_x:.4f}, {robot_y:.4f})")
            logger.info("💡 提示: 请检查ROS2环境和机械臂连接")
        
        return True
    
    def run_continuous(self, enable_voice=True, enable_llm=True, target_name=""):
        """持续运行模式"""
        logger.info("\n🔁 进入持续运行模式 (按Ctrl+C退出)")
        
        try:
            while True:
                self.run_once(enable_voice=enable_voice, enable_llm=enable_llm, target_name=target_name)
                logger.info("\n⏳ 等待5秒后执行下一次...")
                time.sleep(5)
        except KeyboardInterrupt:
            logger.info("\n🛑 用户中断,系统退出")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        if self.cap:
            self.cap.release()
            self.cap = None
        if self.robot and self.robot.node:
            self.robot.node.destroy_node()
            if self.robot.owns_ros_context and rclpy.ok():
                rclpy.shutdown()
            self.robot = None
        logger.info("♻️ 资源已释放")


# ==================== 主入口 ====================
def main():
    import argparse

    parser = argparse.ArgumentParser(description="语音引导机械臂分拣；默认仅检测，不控制机械臂")
    parser.add_argument("--mode", choices=["once", "continuous", "vision_only"], default="vision_only")
    parser.add_argument("--no-voice", action="store_true", help="关闭语音，自动选择可分拣目标")
    parser.add_argument("--no-llm", action="store_true", help="直接将识别文本作为物品名称")
    parser.add_argument("--target", default="", help="指定目标，如 杯子；跳过语音和 LLM")
    parser.add_argument("--device", choices=["auto", "npu", "cpu", "cuda"], default="auto")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model-pt", help="Ultralytics 模型路径")
    parser.add_argument("--model-mindir", help="MindYOLO YOLOv8 MindIR 路径")
    parser.add_argument("--offset", help="标定偏移文件：首行 y，次行 x")
    args = parser.parse_args()

    config = default_config()
    config.update(camera_id=args.camera, device=args.device,
                  enable_robot=args.mode != "vision_only")
    for key, value in [("model_path_pt", args.model_pt),
                       ("model_path_mindir", args.model_mindir), ("offset_path", args.offset)]:
        if value is not None:
            config[key] = value

    system = VoiceGuidedRobotSystem(config)
    try:
        if args.mode == "continuous":
            system.run_continuous(enable_voice=not args.no_voice,
                                  enable_llm=not args.no_llm, target_name=args.target)
        else:
            success = system.run_once(
                enable_voice=args.mode != "vision_only" and not args.no_voice,
                enable_llm=args.mode != "vision_only" and not args.no_llm,
                target_name=args.target)
            return 0 if success else 1
    finally:
        system.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

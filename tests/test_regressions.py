from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import voice_guided_robot_system as app


class RegressionTests(unittest.TestCase):
    def test_empty_target_selects_only_supported_sorting_class(self):
        unsupported = {"class_name": "person", "confidence": 0.99}
        cup = {"class_name": "cup", "confidence": 0.8}
        self.assertIs(app.DecisionLayer.match_target("", [unsupported, cup]), cup)

    def test_apple_and_banana_have_a_destination(self):
        for name, english in [("苹果", "apple"), ("香蕉", "banana")]:
            detection = {"class_name": english, "confidence": 0.8}
            self.assertIs(app.DecisionLayer.match_target(name, [detection]), detection)
            self.assertIn(english, app.SORTING_POSITIONS)

    def test_unsupported_target_does_not_grasp_another_object(self):
        self.assertIsNone(app.DecisionLayer.match_target("筷子", [
            {"class_name": "cup", "confidence": 0.9}
        ]))

    def test_help_does_not_load_models_or_open_camera(self):
        result = subprocess.run([sys.executable, str(Path(app.__file__)), "--help"],
                                capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"--mode", result.stdout)

    def test_vision_mode_does_not_initialize_robot_or_mapper(self):
        camera = MagicMock()
        with patch.object(app, "VisionPerception"), \
             patch.object(app.cv2, "VideoCapture", return_value=camera), \
             patch.object(app, "RobotArmController") as robot, \
             patch.object(app, "CoordinateMapper") as mapper:
            system = app.VoiceGuidedRobotSystem({"enable_robot": False})
            robot.assert_not_called()
            mapper.assert_not_called()
            system.cleanup()
            camera.release.assert_called_once()

    def test_continuous_mode_preserves_disabled_voice_and_llm(self):
        system = app.VoiceGuidedRobotSystem.__new__(app.VoiceGuidedRobotSystem)
        system.run_once = MagicMock(side_effect=KeyboardInterrupt)
        system.cleanup = MagicMock()
        system.run_continuous(enable_voice=False, enable_llm=False, target_name="杯子")
        system.run_once.assert_called_once_with(enable_voice=False, enable_llm=False,
                                               target_name="杯子")

    def test_asr_failure_does_not_turn_into_automatic_grasp(self):
        system = app.VoiceGuidedRobotSystem.__new__(app.VoiceGuidedRobotSystem)
        system.vision = MagicMock()
        with patch("voice_input.asr_recognize", side_effect=RuntimeError("offline")):
            self.assertFalse(system.run_once())
        system.vision.detect.assert_not_called()

    def test_vision_pipeline_saves_result_in_a_chinese_directory(self):
        system = app.VoiceGuidedRobotSystem.__new__(app.VoiceGuidedRobotSystem)
        system.cap = MagicMock()
        system.cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        system.vision = MagicMock()
        system.vision.detect.return_value = {"detections": [{
            "class_name": "cup", "confidence": 0.9, "bbox": [100, 100, 200, 200],
            "center": (150, 150),
        }]}
        system.robot = None
        with tempfile.TemporaryDirectory(prefix="中文路径") as directory:
            with patch.object(app, "__file__", str(Path(directory) / "main.py")):
                self.assertTrue(system.run_once(enable_voice=False, enable_llm=False))
            saved = Path(directory) / "runs/detection_result.jpg"
            self.assertTrue(saved.is_file())
            self.assertIsNotNone(app.cv2.imdecode(np.frombuffer(saved.read_bytes(), dtype=np.uint8),
                                                 app.cv2.IMREAD_COLOR))

    def test_odd_sized_image_has_exact_npu_input_shape(self):
        vision = app.VisionPerception.__new__(app.VisionPerception)
        vision.img_size = 640
        vision.conf_thres = 0.5
        vision.iou_thres = 0.65
        vision.network = MagicMock(return_value=(MagicMock(), ()))
        vision.non_max_suppression = MagicMock(return_value=[])
        vision.scale_coords = MagicMock()
        vision.Tensor = lambda array, dtype: array
        vision.ms = MagicMock()
        vision._detect_mindspore(np.zeros((333, 640, 3), dtype=np.uint8))
        self.assertEqual(vision.network.call_args.args[0].shape, (1, 3, 640, 640))
        self.assertTrue(vision.non_max_suppression.call_args.kwargs["conf_free"])

    def test_gripper_stays_closed_when_lifting(self):
        controller = app.RobotArmController.__new__(app.RobotArmController)
        controller.arm = MagicMock()
        with patch.object(app, "ROS2_AVAILABLE", True), patch.object(app.time, "sleep"):
            controller.grasp_and_place([90, 80, 30, 50, 90], "cup")
        moves = controller.arm.Arm_serial_servo_write6_array.call_args_list
        self.assertEqual(moves[2].args[0][-1], 170)

    def test_invalid_ik_angles_do_not_reach_the_driver(self):
        controller = app.RobotArmController.__new__(app.RobotArmController)
        controller.arm = MagicMock()
        with patch.object(app, "ROS2_AVAILABLE", True):
            with self.assertRaises(ValueError):
                controller.grasp_and_place([float("nan"), 80, 30, 50, 90], "cup")
        controller.arm.Arm_Buzzer_On.assert_not_called()

    def test_offset_order_matches_original_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "offset.txt"
            path.write_text("0.016\n0.01\n", encoding="utf-8")
            mapper = app.CoordinateMapper(str(path))
            self.assertEqual(mapper.pixel_to_robot_base(320, 480), (0.01, 0.20600000000000002))

    def test_llm_json_keeps_names_without_quotes(self):
        from intent import parse_targets
        self.assertEqual(parse_targets('["杯子", "苹果"]'), ["杯子", "苹果"])
        self.assertEqual(parse_targets("[]"), [])
        with self.assertRaises(ValueError):
            parse_targets('{"item": "杯子"}')


if __name__ == "__main__":
    unittest.main()

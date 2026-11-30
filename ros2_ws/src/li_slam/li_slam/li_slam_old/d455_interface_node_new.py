#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import Imu

from cv_bridge import CvBridge
import cv2

from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from rclpy.qos import HistoryPolicy

from frontend import Frontend
from landmark_manager import LandmarkManager
from visualization import Visualizer


class D455Interface(Node):

    def __init__(self):

        super().__init__('d455_interface')

        self.bridge = CvBridge()

        self.rgb_count = 0
        self.depth_count = 0

        # To solve the QoS warning
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10 )
        
        #--------------------------- Subscriptions ---------------------------#
        self.create_subscription(
            Image,
            "/camera/camera/color/image_raw",
            self.rgb_callback,
            10
        )
        self.create_subscription(
            Image,
            "/camera/camera/aligned_depth_to_color/image_raw",
            self.depth_callback,
            10
        )
        self.create_subscription(
            Imu,
            "/camera/camera/gyro/sample",
            self.gyro_callback,
            sensor_qos          # Earlier kept 50
        )
        self.create_subscription(
            Imu,
            "/camera/camera/accel/sample",
            self.accel_callback,
            sensor_qos          # Earlier kept 50
        )

        self.get_logger().info("D455 Interface Started")
    

    def rgb_callback(self, msg):

        self.rgb_count += 1

        # Receive the RGB image and convert it to OpenCV format
        frame = self.bridge.imgmsg_to_cv2( msg, desired_encoding = 'bgr8' )

        # Convert to Grayscale for Feature Detection
        gray = cv2.cvtColor( frame, cv2.COLOR_BGR2GRAY )



        frontend_result = self.frontend.process_frame(
            gray
        )
        active_landmarks = self.landmark_manager.update(
            frontend_result
        )
        display = self.visualizer.draw(
            frame,
            frontend_result,
            active_landmarks
        )
        cv2.imshow(
            "ORB Features",
            display
        )
        cv2.waitKey(1)



        # Detect ORB Features
        keypoints, descriptors = self.detect_orb_features(gray)

        good_new, good_old, redetect, initialize = self.track_features(gray)

        if initialize:      return

        self.visualize_features(frame, good_new, good_old, redetect)

        if redetect:        return
        
        self.update_landmarks(descriptors, keypoints)
        print(f"Landmarks Count: {len(self.landmarks)}")

        # Update For Next Frame     # Store previous frame
        self.prev_gray = gray.copy()
        self.prev_points = good_new.reshape(-1, 1, 2)

        ''' # Phase 2 (Old)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        if descriptors is not None:
            print(descriptors.shape)
            # This confirms 32-bit ORB descriptors are available
        frame_features = cv2.drawKeypoints(frame, keypoints, None)
        '''


    def depth_callback(self,msg):
        self.depth_count += 1
        depth = self.bridge.imgmsg_to_cv2( msg, desired_encoding = 'passthrough' )
        depth_vis = cv2.convertScaleAbs(depth, alpha = 0.03 )
        cv2.imshow("Depth", depth_vis)
        cv2.waitKey(1)


    def gyro_callback(self,msg):
        # print("GYRO RECEIVED")
        pass


    def accel_callback(self,msg):
        # print("ACCEL RECEIVED")
        pass
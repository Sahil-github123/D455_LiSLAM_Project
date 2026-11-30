#!/usr/bin/env python3

import cv2
import numpy as np


class Frontend:
    def __init__(self):

        self.min_tracking_features = 200        # When tracking becomes weak we re-run ORB (Tracked Features < Threshold)

        # ORB feature detector
        self.orb = cv2.ORB_create( nfeatures=1000 )

        # Optical Flow Tracking Variables
        self.prev_gray = None
        self.prev_points = None


    def detect_orb_features(self, gray):
        keypoints, descriptors = \
            self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors
    

    def track_features(self, gray):
        # Optical Flow Tracking
        # First frame
        initialize = False
        if self.prev_gray is None:
            keypoints = self.orb.detect(gray, None)
            
            points = np.array(
                [kp.pt for kp in keypoints],
                dtype=np.float32
            ).reshape(-1,1,2)

            self.prev_gray = gray.copy()
            self.prev_points = points
            initialize = True
            return None, None, False, initialize

        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray,
            self.prev_points, None
        )

        # Keep Only Good Tracks
        good_new = next_points[status.flatten() == 1]
        good_old = self.prev_points[status.flatten() == 1]
        # Meaning: status = 1 = Feature successfully tracked  ,  status = 0 = Feature lost

        # Re-Detection (Because lost features never come back)
        # if len(good_new) < 200:
        redetect = False
        tracked_count = len(good_new)
        if tracked_count < self.min_tracking_features:
            keypoints = self.orb.detect(gray, None)

            new_points = np.array(
                [kp.pt for kp in keypoints],
                dtype = np.float32
            ).reshape(-1,1,2)

            self.prev_points = new_points
            self.prev_gray = gray.copy()
            redetect = True
            
        return good_new, good_old, redetect, initialize
    

    # def descriptor_matching(self):
    #     pass
    # def depth_lookup(self):
    #     pass

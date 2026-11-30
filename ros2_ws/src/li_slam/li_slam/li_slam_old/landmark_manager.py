#!/usr/bin/env python3

import cv2
import numpy as np


class Landmark:
    def __init__(self):

        # Landmarks storage
        self.landmarks = {}
        self.next_landmark_id = 0
        self.bf = cv2.BFMatcher( cv2.NORM_HAMMING, crossCheck=True )

    
    def update_landmarks(self, descriptors, keypoints):
        if descriptors is None:
            return

        for kp, des in zip(keypoints, descriptors):
            landmark = Landmark(self.next_landmark_id, des, kp.pt)

            self.landmarks[self.next_landmark_id] = landmark
            
            self.next_landmark_id += 1
        
    
    '''
    Eventually this file owns
        Landmark
        Descriptor
        Observation count
        Last seen
        Age
        Track history
    '''

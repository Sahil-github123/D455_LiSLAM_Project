#!/usr/bin/env python3

import time
import cv2


class Visualizer:
    def __init__(self):
        
        self.prev_time = time.time()
    

    def visualize_features(self, frame, good_new, good_old, redetect):
        # Draw Tracks/Motion Vectors
        frame_features = frame.copy()

        for new, old in zip(good_new, good_old):
            x_new, y_new = new.ravel()
            x_old, y_old = old.ravel()

            cv2.line(frame_features,
                     (int(x_old), int(y_old)), (int(x_new), int(y_new)),
                     (0,255,0), 2
            )
            cv2.circle(frame_features, (int(x_new), int(y_new)),
                        3,  (0,0,255),  -1
            )

        # Redetecting Message
        if redetect:
            cv2.putText(frame_features, "REDETECTING", (20,120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2
            )
            cv2.imshow("ORB Features", frame_features)
            cv2.waitKey(1)
            return   # Return cause mixing them in the same frame gets messy, so: Detect, Store, Wait for next frame, Track again.

        # Display
        current = time.time()
        fps = 1.0/(current-self.prev_time)
        self.prev_time = current

        cv2.putText(
            frame_features,
            # f"Features: {len(keypoints)}",
            f"Tracked: {len(good_new)}",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )
        cv2.putText(
            frame_features,
            f"FPS: {fps:.1f}",
            (20,80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255,0,0),
            2
        )
        cv2.imshow("ORB Features", frame_features)
        # cv2.imshow("RGB",frame)
        cv2.waitKey(1)


    '''
    Later this file also gets
        draw_landmark_ids()
        draw_pose()
        draw_map()
    '''
    
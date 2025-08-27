import os
import random
import math
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# DeepSORT imports (use your existing deep_sort_master package path)
from deep_sort_master.deep_sort_master.deep_sort.tracker import Tracker as DeepSortTracker
from deep_sort_master.deep_sort_master.tools import generate_detections as gdet
from deep_sort_master.deep_sort_master.deep_sort import nn_matching
from deep_sort_master.deep_sort_master.deep_sort.detection import Detection

# ----------------------------
# Track class with frame-skipping heading stabilization
# ----------------------------
class Track:
    def __init__(self, track_id, bbox, skip_frames=3):
        """
        bbox: [x1, y1, x2, y2] (top-left, bottom-right)
        skip_frames: calculate heading based on displacement every skip_frames
        """
        self.track_id = track_id
        self.bbox = bbox
        self.positions = deque(maxlen=30)  # store raw centers each frame
        self.speeds = deque(maxlen=20)
        self.skip_frames = skip_frames
        self.frame_counter = 0

        # For heading calculation: last position used to compute heading
        self.last_direction_pos = None
        self.last_stable_direction = None  # degrees in [0,360)

        # Initialize
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.positions.append((cx, cy))
        self.last_direction_pos = (cx, cy)

    def update_position(self, bbox, fps=30, min_move_px=2, heading_threshold_deg=15):
        """
        Call this every time the bounding box is updated for this track.
        We update speed per-frame but only update heading every skip_frames using displacement.
        """
        self.bbox = bbox
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0

        prev_x, prev_y = self.positions[-1]
        # Append new raw center (we still keep every frame position for speed smoothing)
        self.positions.append((cx, cy))

        # Instantaneous delta and speed
        dx = cx - prev_x
        dy = cy - prev_y
        dist = math.hypot(dx, dy)
        speed_px_s = dist * fps
        self.speeds.append(speed_px_s)

        # Maintain a frame counter and update heading every self.skip_frames frames
        self.frame_counter += 1
        if self.frame_counter >= self.skip_frames:
            dir_dx = cx - self.last_direction_pos[0]
            dir_dy = cy - self.last_direction_pos[1]
            dir_dist = math.hypot(dir_dx, dir_dy)

            # Only update heading if displacement across skip interval is meaningful
            if dir_dist > min_move_px:
                angle = math.degrees(math.atan2(dir_dy, dir_dx))
                if angle < 0:
                    angle += 360  # normalize to [0,360)

                # If no previous heading, accept it. Otherwise apply a heading-lock threshold.
                if self.last_stable_direction is None:
                    self.last_stable_direction = angle
                else:
                    diff = abs(angle - self.last_stable_direction)
                    if diff > 180:
                        diff = 360 - diff
                    # Update heading only if change is larger than threshold (avoids small flips)
                    if diff > heading_threshold_deg:
                        self.last_stable_direction = angle

            # reset base position and counter
            self.last_direction_pos = (cx, cy)
            self.frame_counter = 0

    def get_average_speed(self):
        if not self.speeds:
            return 0.0
        # median is robust against spikes
        return float(np.median(self.speeds))

    def get_average_direction(self):
        # Return stable heading if available, otherwise 0
        return float(self.last_stable_direction) if self.last_stable_direction is not None else 0.0


# ----------------------------
# DeepSort wrapper that maintains persistent Track objects
# ----------------------------
class TrackerDS:
    def __init__(self, encoder_model_filename='model_data/mars-small128.pb', max_cosine_distance=0.4, nn_budget=None, skip_frames=3):
        metric = nn_matching.NearestNeighborDistanceMetric("cosine", max_cosine_distance, nn_budget)
        self.tracker = DeepSortTracker(metric)
        self.encoder = gdet.create_box_encoder(encoder_model_filename, batch_size=1)
        self.enhanced_tracks = {}  # map track_id -> Track instance
        self.skip_frames = skip_frames

    def update(self, frame, detections, fps=30):
        """
        detections: list of [x1, y1, x2, y2, score]
        frame: full BGR image used by encoder
        """
        if len(detections) == 0:
            self.tracker.predict()
            self.tracker.update([])
            self._sync_enhanced_with_tracker(fps)
            return

        # convert boxes to xywh for encoder (x, y, w, h)
        bboxes_xywh = np.asarray([d[:4] for d in detections], dtype=float)
        # YOLO detections are x1,y1,x2,y2 -> convert to x,y,w,h
        bboxes_xywh[:, 2:] = bboxes_xywh[:, 2:] - bboxes_xywh[:, 0:2]

        scores = [d[4] for d in detections]

        features = self.encoder(frame, bboxes_xywh)

        dets = []
        for i, bbox_xywh in enumerate(bboxes_xywh):
            dets.append(Detection(bbox_xywh, scores[i], features[i]))

        self.tracker.predict()
        self.tracker.update(dets)

        # After DeepSORT updated internal tracks, map them to our Track objects
        self._sync_enhanced_with_tracker(fps)

    def _sync_enhanced_with_tracker(self, fps):
        """
        Iterate current confirmed tracks from DeepSORT and update or create persistent Track objects.
        Remove any enhanced_tracks that are not present anymore.
        """
        current_ids = set()
        for ds_track in self.tracker.tracks:
            # only confirmed and recently updated tracks
            if not ds_track.is_confirmed() or ds_track.time_since_update > 1:
                continue

            track_id = ds_track.track_id
            current_ids.add(track_id)

            # DeepSort provides bbox as tlbr: (minx, miny, maxx, maxy)
            bbox_tlbr = ds_track.to_tlbr()
            # Ensure bbox is floats
            bbox = [float(bbox_tlbr[0]), float(bbox_tlbr[1]), float(bbox_tlbr[2]), float(bbox_tlbr[3])]

            if track_id in self.enhanced_tracks:
                # Update existing Track (preserves history and heading lock)
                self.enhanced_tracks[track_id].update_position(bbox, fps=fps)
            else:
                # Create new persistent Track
                t = Track(track_id, bbox, skip_frames=self.skip_frames)
                # ensure initial last_direction_pos is set appropriately
                self.enhanced_tracks[track_id] = t

        # Remove tracks not present anymore
        lost_ids = [tid for tid in list(self.enhanced_tracks.keys()) if tid not in current_ids]
        for tid in lost_ids:
            del self.enhanced_tracks[tid]

    def get_tracks(self):
        """
        Returns a list of persistent Track objects for downstream analysis/drawing
        """
        return list(self.enhanced_tracks.values())


import os
import math
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

from updated_tracker import TrackerDS


class CrowdFlowAnalyzer:
    def __init__(self, pixels_per_meter=50):
        self.pixels_per_meter = pixels_per_meter
        self.flow_history = deque(maxlen=120)

    def analyze_crowd_flow(self, tracks, fps=30):
        if not tracks:
            return self._empty_flow_data()

        flow_vectors = []
        speeds = []
        directions = []

        min_speed_threshold_px_s = 10  # pixels per second

        for t in tracks:
            speed = t.get_average_speed()
            direction = t.get_average_direction()
            if speed > min_speed_threshold_px_s:
                speeds.append(speed)
                directions.append(direction)
                speed_mps = speed / self.pixels_per_meter
                flow_x = speed_mps * math.cos(math.radians(direction))
                flow_y = speed_mps * math.sin(math.radians(direction))
                flow_vectors.append((flow_x, flow_y))

        if not flow_vectors:
            return self._empty_flow_data()

        avg_flow_x = np.mean([v[0] for v in flow_vectors])
        avg_flow_y = np.mean([v[1] for v in flow_vectors])
        flow_magnitude = math.hypot(avg_flow_x, avg_flow_y)
        flow_direction = math.degrees(math.atan2(avg_flow_y, avg_flow_x))
        if flow_direction < 0:
            flow_direction += 360

        if len(directions) > 1:
            angles_rad = [math.radians(d) for d in directions]
            mean_cos = np.mean([math.cos(a) for a in angles_rad])
            mean_sin = np.mean([math.sin(a) for a in angles_rad])
            consistency = math.hypot(mean_cos, mean_sin)
        else:
            consistency = 1.0

        flow_data = {
            'avg_speed_mps': np.mean(speeds) / self.pixels_per_meter,
            'avg_direction': flow_direction,
            'flow_magnitude': flow_magnitude,
            'dominant_direction': self._get_dominant_direction_name(flow_direction),
            'num_moving_objects': len(flow_vectors),
            'flow_consistency': consistency,
            'speed_std': np.std(speeds) / self.pixels_per_meter if len(speeds) > 1 else 0
        }

        self.flow_history.append(flow_data)
        return flow_data

    def _get_dominant_direction_name(self, angle):
        directions = ['East', 'Northeast', 'North', 'Northwest', 'West',
                      'Southwest', 'South', 'Southeast']
        index = int((angle + 22.5) // 45) % 8
        return directions[index]

    def _empty_flow_data(self):
        return {
            'avg_speed_mps': 0,
            'avg_direction': 0,
            'flow_magnitude': 0,
            'dominant_direction': 'stationary',
            'num_moving_objects': 0,
            'flow_consistency': 0,
            'speed_std': 0
        }

    def get_smoothed_flow(self, window_size=10):
        if len(self.flow_history) < window_size:
            return self.flow_history[-1] if self.flow_history else self._empty_flow_data()
        recent = list(self.flow_history)[-window_size:]
        return {
            'avg_speed_mps': np.mean([f['avg_speed_mps'] for f in recent]),
            'flow_magnitude': np.mean([f['flow_magnitude'] for f in recent]),
            'num_moving_objects': np.mean([f['num_moving_objects'] for f in recent]),
            'flow_consistency': np.mean([f['flow_consistency'] for f in recent]),
            'dominant_direction': recent[-1]['dominant_direction']
        }


# ----------------------------
# Drawing helper (uses stable directions)
# ----------------------------
def draw_enhanced_visualization(frame, tracks, flow_data, show_individual_arrows=True):
    h, w = frame.shape[:2]
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        color = (0, 255, 0)
        speed = t.get_average_speed()
        track_id = t.track_id

        # bbox
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"ID:{track_id} {speed:.0f}px/s", (int(x1), int(y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if show_individual_arrows and speed > 10:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            direction = t.get_average_direction()
            arrow_length = min(40, speed / 3.0)
            end_x = int(cx + arrow_length * math.cos(math.radians(direction)))
            end_y = int(cy + arrow_length * math.sin(math.radians(direction)))
            cv2.arrowedLine(frame, (cx, cy), (end_x, end_y), (255, 255, 0), 2, tipLength=0.3)

    # Overall flow arrow (top-right)
    if flow_data['flow_magnitude'] > 0.01:
        start = (w - 120, 80)
        arrow_length = min(100, flow_data['flow_magnitude'] * 50)
        end_x = int(start[0] + arrow_length * math.cos(math.radians(flow_data['avg_direction'])))
        end_y = int(start[1] + arrow_length * math.sin(math.radians(flow_data['avg_direction'])))
        cv2.arrowedLine(frame, start, (end_x, end_y), (0, 0, 255), 4, tipLength=0.3)
        cv2.putText(frame, "Overall Flow", (w - 200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Stats box
    lines = [
        "Crowd Analytics:",
        f"Speed: {flow_data['avg_speed_mps']:.2f} m/s",
        f"Direction: {flow_data['dominant_direction']}",
        f"Flow Mag: {flow_data['flow_magnitude']:.2f} m/s",
        f"Moving: {flow_data['num_moving_objects']}",
        f"Consistency: {flow_data['flow_consistency']:.2f}",
        f"Std Speed: {flow_data['speed_std']:.2f} m/s"
    ]
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (340, 5 + len(lines) * 24 + 6), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    for i, l in enumerate(lines):
        cv2.putText(frame, l, (12, 30 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255) if i == 0 else (255, 255, 255), 1 if i else 2)
    return frame


# ----------------------------
# Main: YOLO detection -> DeepSORT wrapper -> visualization -> output video
# ----------------------------
def main():
    video_path = os.path.join('.', 'images', 'bird_view.mp4')
    out_path = os.path.join('.', 'out_with_flow_analysis.mp4')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video:", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # Initialize YOLO and TrackerDS
    model = YOLO("yolov8n.pt")  # update path to your YOLO model if needed
    tracker_ds = TrackerDS(encoder_model_filename='model_data/mars-small128.pb', skip_frames=3)
    crowd_analyzer = CrowdFlowAnalyzer(pixels_per_meter=50)

    detection_threshold = 0.45
    frame_count = 0

    ret, frame = cap.read()
    while ret:
        frame_count += 1

        # YOLO detection (result.boxes)
        results = model(frame)
        detections = []
        for res in results:
            # result.boxes.data returns list of [x1,y1,x2,y2,score,cls]
            for r in res.boxes.data.tolist():
                x1, y1, x2, y2, score, cls = r
                if score >= detection_threshold:
                    detections.append([float(x1), float(y1), float(x2), float(y2), float(score)])

        # Update tracker wrapper (this will update persistent Track objects)
        tracker_ds.update(frame, detections, fps=int(fps))

        # Get stable tracks
        tracks = tracker_ds.get_tracks()

        # Analyze flow using stable track headings
        flow_data = crowd_analyzer.analyze_crowd_flow(tracks, fps=int(fps))

        # Periodic smoothed prints
        if frame_count % int(max(1, fps // 2)) == 0:  # print twice per second
            sm = crowd_analyzer.get_smoothed_flow(window_size=10)
            print(f"[Frame {frame_count}] AvgSpeed: {sm['avg_speed_mps']:.2f} m/s, "
                  f"Dir: {sm['dominant_direction']}, Consistency: {sm['flow_consistency']:.2f}, "
                  f"Moving: {int(sm['num_moving_objects'])}")

        # Draw and save
        out_frame = draw_enhanced_visualization(frame.copy(), tracks, flow_data, show_individual_arrows=True)
        writer.write(out_frame)

        ret, frame = cap.read()

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
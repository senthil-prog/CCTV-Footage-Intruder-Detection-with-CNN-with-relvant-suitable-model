"""
Simple app to upload an image via a web form 
and view the inference results on the image in the browser.
"""
import argparse
import io
import os
from PIL import Image
import cv2
import numpy as np
import json
from datetime import datetime, timedelta
from collections import defaultdict, deque
import base64

import torch
from flask import Flask, render_template, request, redirect, Response, jsonify
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

app = Flask(__name__)

# Global variables for statistics tracking
detection_stats = {
    'total_detections': 0,
    'object_counts': defaultdict(int),
    'confidence_scores': deque(maxlen=1000),  # Keep last 1000 scores
    'detection_times': deque(maxlen=100),     # Keep last 100 detection times
    'hourly_detections': defaultdict(int),
    'class_confidence': defaultdict(list)
}

# Time-series data for real-time graphs
time_series_data = {
    'timestamps': deque(maxlen=50),
    'detection_counts': deque(maxlen=50),
    'avg_confidence': deque(maxlen=50)
}

#'''
# Load Pre-trained Model using ultralytics
model = YOLO('yolov5s.pt')  # This will automatically download the model if not present
#'''
# Load Custom Model
#model = YOLO("./best_damage.pt")

# Set Model Settings
# For ultralytics YOLO, we set these during inference
# model.conf = 0.6  # confidence threshold (0-1)
# model.iou = 0.45  # NMS IoU threshold (0-1) 

from io import BytesIO

def track_detection_stats(result, detection_time):
    """Track detection statistics for graph generation"""
    global detection_stats, time_series_data
    
    current_time = datetime.now()
    hour_key = current_time.strftime('%H:00')
    
    # Count detections in this frame
    frame_detections = 0
    frame_confidences = []
    
    if result.boxes is not None:
        for box in result.boxes:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            
            # Update statistics
            detection_stats['total_detections'] += 1
            detection_stats['object_counts'][class_name] += 1
            detection_stats['confidence_scores'].append(confidence)
            detection_stats['class_confidence'][class_name].append(confidence)
            
            frame_detections += 1
            frame_confidences.append(confidence)
    
    # Update hourly detections
    detection_stats['hourly_detections'][hour_key] += frame_detections
    detection_stats['detection_times'].append(detection_time)
    
    # Update time series data
    time_series_data['timestamps'].append(current_time.strftime('%H:%M:%S'))
    time_series_data['detection_counts'].append(frame_detections)
    avg_conf = np.mean(frame_confidences) if frame_confidences else 0
    time_series_data['avg_confidence'].append(avg_conf)

def gen():
    cap=cv2.VideoCapture(0)
    # Read until video is completed
    while(cap.isOpened()):
        
        # Capture frame-by-fram ## read the camera frame
        success, frame = cap.read()
        if success == True:

            ret,buffer=cv2.imencode('.jpg',frame)
            frame=buffer.tobytes()
            
            #print(type(frame))

            img = Image.open(io.BytesIO(frame))
            start_time = datetime.now()
            results = model(img, imgsz=640, conf=0.6, iou=0.45)
            detection_time = (datetime.now() - start_time).total_seconds()
            
            # Track detection statistics
            track_detection_stats(results[0], detection_time)
            
            # Get the annotated image from ultralytics YOLO
            annotated_frame = results[0].plot()  # This returns the image with bounding boxes
            
            # Convert from RGB to BGR for OpenCV
            img_BGR = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

            #print(type(img))
            #print(img.shape)
            #frame = img
            #ret,buffer=cv2.imencode('.jpg',img)
            #frame=buffer.tobytes()
            #print(type(frame))
            #for img in results.imgs:
                #img = Image.fromarray(img)
            #ret,img=cv2.imencode('.jpg',img)
            #img=img.tobytes()

            #encode output image to bytes
            #img = cv2.imencode('.jpg', img)[1].tobytes()
            #print(type(img))
        else:
            break
        #print(cv2.imencode('.jpg', img)[1])

        #print(b)
        #frame = img_byte_arr

        # Encode BGR image to bytes so that cv2 will convert to RGB
        frame = cv2.imencode('.jpg', img_BGR)[1].tobytes()
        #print(frame)
        
        yield(b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def generate_object_count_chart():
    """Generate object count bar chart"""
    plt.figure(figsize=(10, 6))
    if detection_stats['object_counts']:
        objects = list(detection_stats['object_counts'].keys())
        counts = list(detection_stats['object_counts'].values())
        
        plt.bar(objects, counts, color='skyblue', edgecolor='navy', alpha=0.7)
        plt.title('Object Detection Counts', fontsize=16, fontweight='bold')
        plt.xlabel('Object Types', fontsize=12)
        plt.ylabel('Detection Count', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No detections yet', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Object Detection Counts', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
    img_buffer.seek(0)
    plt.close()
    return base64.b64encode(img_buffer.getvalue()).decode()

def generate_confidence_histogram():
    """Generate confidence score histogram"""
    plt.figure(figsize=(10, 6))
    if detection_stats['confidence_scores']:
        plt.hist(detection_stats['confidence_scores'], bins=20, color='lightgreen', 
                edgecolor='darkgreen', alpha=0.7)
        plt.title('Confidence Score Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Confidence Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        
        # Add mean line
        mean_conf = np.mean(detection_stats['confidence_scores'])
        plt.axvline(mean_conf, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_conf:.3f}')
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'No detections yet', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Confidence Score Distribution', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
    img_buffer.seek(0)
    plt.close()
    return base64.b64encode(img_buffer.getvalue()).decode()

def generate_time_series_chart():
    """Generate real-time detection time series"""
    plt.figure(figsize=(12, 6))
    if time_series_data['timestamps']:
        timestamps = list(time_series_data['timestamps'])
        detection_counts = list(time_series_data['detection_counts'])
        avg_confidence = list(time_series_data['avg_confidence'])
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # Detection counts over time
        ax1.plot(timestamps, detection_counts, marker='o', color='blue', linewidth=2)
        ax1.set_title('Real-time Detection Counts', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Detections per Frame', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Average confidence over time
        ax2.plot(timestamps, avg_confidence, marker='s', color='orange', linewidth=2)
        ax2.set_title('Average Confidence Over Time', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Time', fontsize=12)
        ax2.set_ylabel('Average Confidence', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45)
        plt.tight_layout()
    else:
        plt.text(0.5, 0.5, 'No time series data yet', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Real-time Detection Time Series', fontsize=16, fontweight='bold')
    
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
    img_buffer.seek(0)
    plt.close()
    return base64.b64encode(img_buffer.getvalue()).decode()

def generate_performance_chart():
    """Generate detection performance metrics"""
    plt.figure(figsize=(10, 6))
    if detection_stats['detection_times']:
        times = list(detection_stats['detection_times'])
        
        plt.plot(times, marker='o', color='purple', linewidth=2, alpha=0.7)
        plt.title('Detection Performance (Processing Time)', fontsize=16, fontweight='bold')
        plt.xlabel('Frame Number', fontsize=12)
        plt.ylabel('Processing Time (seconds)', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add average line
        avg_time = np.mean(times)
        plt.axhline(avg_time, color='red', linestyle='--', linewidth=2, 
                   label=f'Average: {avg_time:.3f}s')
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'No performance data yet', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Detection Performance (Processing Time)', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
    img_buffer.seek(0)
    plt.close()
    return base64.b64encode(img_buffer.getvalue()).decode()

@app.route('/')
def index():
    
    return render_template('index.html')

@app.route('/video')
def video():
    """Video streaming route. Put this in the src attribute of an img tag."""

    return Response(gen(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/dashboard')
def dashboard():
    """Dashboard page with graphs"""
    return render_template('dashboard.html')

@app.route('/api/stats')
def get_stats():
    """API endpoint to get current statistics"""
    stats = {
        'total_detections': detection_stats['total_detections'],
        'unique_objects': len(detection_stats['object_counts']),
        'avg_confidence': np.mean(detection_stats['confidence_scores']) if detection_stats['confidence_scores'] else 0,
        'avg_processing_time': np.mean(detection_stats['detection_times']) if detection_stats['detection_times'] else 0,
        'object_counts': dict(detection_stats['object_counts'])
    }
    return jsonify(stats)

@app.route('/api/chart/object_counts')
def chart_object_counts():
    """API endpoint for object counts chart"""
    chart_data = generate_object_count_chart()
    return jsonify({'chart': chart_data})

@app.route('/api/chart/confidence')
def chart_confidence():
    """API endpoint for confidence histogram"""
    chart_data = generate_confidence_histogram()
    return jsonify({'chart': chart_data})

@app.route('/api/chart/timeseries')
def chart_timeseries():
    """API endpoint for time series chart"""
    chart_data = generate_time_series_chart()
    return jsonify({'chart': chart_data})

@app.route('/api/chart/performance')
def chart_performance():
    """API endpoint for performance chart"""
    chart_data = generate_performance_chart()
    return jsonify({'chart': chart_data})
'''                        
@app.route('/video')
def video():
    return Response(generate_frames(),mimetype='multipart/x-mixed-replace; boundary=frame')
'''
'''
@app.route("/", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        file = request.files["file"]
        if not file:
            return

        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        results = model(img, size=640)

        # for debugging
        # data = results.pandas().xyxy[0].to_json(orient="records")
        # return data

        results.render()  # updates results.imgs with boxes and labels
        for img in results.imgs:
            img_base64 = Image.fromarray(img)
            img_base64.save("static/image0.jpg", format="JPEG")
        return redirect("static/image0.jpg")

    return render_template("index.html")
'''

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flask app exposing yolov5 models")
    parser.add_argument("--port", default=5000, type=int, help="port number")
    args = parser.parse_args()
    '''
    model = torch.hub.load(
        "ultralytics/yolov5", "yolov5s", pretrained=True, force_reload=True
    ).autoshape()  # force_reload = recache latest code
    model.eval()
    '''
    app.run(host="0.0.0.0", port=args.port)  # debug=True causes Restarting with stat

# Docker Shortcuts
# docker build --tag yolov5 .
# docker run --env="DISPLAY" --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" --device="/dev/video0:/dev/video0" yolov5

from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from collections import Counter

app = Flask(__name__)
cap = cv2.VideoCapture(0)
history = []
current_action = 0

def get_gesture():
    global current_action
    while True:
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        
        # Define ROI (Right side)
        roi = frame[100:400, 350:600]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 30, 60]), np.array([20, 255, 255]))
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        if contours:
            hand = max(contours, key=cv2.contourArea)
            if cv2.contourArea(hand) > 2000:
                hull = cv2.convexHull(hand, returnPoints=False)
                defects = cv2.convexityDefects(hand, hull)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start, end, far = hand[s][0], hand[e][0], hand[f][0]
                        a = np.linalg.norm(end - start); b = np.linalg.norm(far - start); c = np.linalg.norm(end - far)
                        angle = np.arccos((b**2 + c**2 - a**2) / (2*b*c))
                        if angle <= np.pi/2: count += 1
                    count += 1
        
        history.append(count)
        if len(history) > 10: history.pop(0)
        current_action = Counter(history).most_common(1)[0][0]

        # Stream the video feed
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(get_gesture(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_data')
def get_data():
    return jsonify(action=current_action)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
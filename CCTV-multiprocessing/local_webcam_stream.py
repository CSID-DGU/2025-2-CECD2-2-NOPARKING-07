#!/usr/bin/env python3
"""
로컬 웹캠을 HTTP 스트림으로 제공하는 서버
원격 서버에서 이 스트림을 사용할 수 있습니다.
"""
import cv2
from flask import Flask, Response
import argparse
import threading

app = Flask(__name__)

# 전역 변수
cap = None
lock = threading.Lock()

def generate_frames():
    """프레임 생성기"""
    global cap
    while True:
        with lock:
            if cap is None:
                break
            ret, frame = cap.read()
            if not ret:
                break
            # 프레임 크기 조정 (선택사항 - 성능 향상)
            # frame = cv2.resize(frame, (640, 480))
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """비디오 스트림 엔드포인트"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    """상태 확인 페이지"""
    return '''
    <html>
    <head><title>Webcam Stream</title></head>
    <body>
        <h1>Webcam Stream Server</h1>
        <p>Stream is running!</p>
        <p>Use this URL in remote server: http://YOUR_LOCAL_IP:PORT/video_feed</p>
        <p>Your local IP: Check with ipconfig (Windows) or ifconfig (Linux/Mac)</p>
    </body>
    </html>
    '''

def main():
    global cap
    
    parser = argparse.ArgumentParser(description='Local Webcam Stream Server')
    parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument('--port', type=int, default=8080, help='Server port (default: 8080)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host (default: 0.0.0.0)')
    args = parser.parse_args()
    
    # 웹캠 열기
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        return
    
    # 웹캠 속성 설정
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print(f"Camera {args.camera} opened successfully")
    print(f"Streaming server starting on http://{args.host}:{args.port}")
    print(f"Stream URL: http://YOUR_LOCAL_IP:{args.port}/video_feed")
    print("Press Ctrl+C to stop")
    
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False)
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        if cap is not None:
            cap.release()
        print("Server stopped")

if __name__ == '__main__':
    main()


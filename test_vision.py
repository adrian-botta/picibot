import base64
from libcamera import Transform
from picamera2 import Picamera2
from openai import OpenAI
import cv2

client = OpenAI()
camera = Picamera2()
config = camera.create_still_configuration(
    main={"size": (640, 480)}, transform=Transform(hflip=1, vflip=1))  # camera is mounted upside down
camera.configure(config)
camera.start()

# Capture a frame
frame = camera.capture_array()
camera.stop()

# Picamera2 gives RGB; OpenCV encodes as BGR, so convert to avoid swapped colors
frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
_, jpeg_bytes = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 50])
b64_image = base64.b64encode(jpeg_bytes).decode('utf-8')

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe what you see in this image in one sentence."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}}
            ]
        }
    ],
    max_tokens=100
)

print(response.choices[0].message.content)

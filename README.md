# Automated Pothole and Road Damage Detection Using Dashcam Video

Detects potholes in dashcam images and video using Python and OpenCV. An optional YOLO model can be used for better accuracy.

## Demo
![Demo](images/demo.png)

## Tech Stack
Python, OpenCV, NumPy (optional: Ultralytics YOLO)

## Setup
1. `git clone https://github.com/your-username/pothole-detection-dashcam.git`
2. `cd pothole-detection-dashcam`
3. `pip install -r requirements.txt`
4. Run on an image: `python main.py --input sample/road.jpg`
5. Run on a video: `python main.py --input path/to/video.mp4`
6. Run with a YOLO model: `python main.py --input path/to/video.mp4 --weights best.pt`

Results are saved in the `output/` folder.

## How it works
- Looks only at the road region (lower half of the frame)
- Finds regions darker than the surrounding road surface
- Cleans noise with morphological operations
- Draws bounding boxes and shows the pothole count on each frame

## Future work
- Train a YOLO model on a labelled pothole dataset
- Add road damage and drowsiness detection
- Log GPS location of detected potholes

## Author
Your Name, B.Tech CSE, Kalam Institute of Technology, Berhampur

# OpenCV Feature Tracking

This project is a simple real-time feature tracking demo using a webcam and OpenCV.

## Overview

This program detects feature points from a webcam image and tracks their movement between consecutive frames using optical flow.

It is intended as a basic computer vision project for learning visual tracking, which is related to SLAM, robot perception, and motion estimation.

## Features

* Real-time webcam input
* Feature point detection using Shi-Tomasi corner detection
* Optical flow tracking using the Lucas-Kanade method
* Visualization of feature point movement
* Reset feature points with the `r` key
* Exit with the `q` key

##Environment

OS	Windows
CPU	Intel Core i5
Memory	8GB RAM

## Technologies

* Python
* OpenCV
* NumPy
* Webcam

## How to Run

```bash
pip install -r requirements.txt
python src/main.py
```

## Controls

* `q`: Quit
* `r`: Reset feature points

## What I Learned

* How to detect feature points in camera images
* How to track points between frames
* How optical flow can be used for motion estimation
* How visual tracking relates to SLAM and robot perception

## Future Improvements

* Add camera calibration
* Estimate camera motion from feature movement
* Add feature matching between saved images
* Extend this project toward visual odometry

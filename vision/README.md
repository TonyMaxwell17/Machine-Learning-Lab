# Offline face tracking

The original camera exercise used a device-specific cascade and serial controller. This portable version uses the OpenCV Haar model and reports offsets for the largest detected box. It has no motor output, camera access or identity matching.

~~~sh
python face_tracking.py
python -m pip install opencv-python-headless==4.12.0.88
python face_tracking.py local_image.jpg
~~~

Use a separate Python 3.13 environment. The tested OpenCV 5.1.0 wheel does not expose CascadeClassifier. The first command checks centre and offset geometry with synthetic boxes. The second example accepts a local image you are allowed to process. The 30-pixel dead band and gain are classroom parameters. No image is saved.

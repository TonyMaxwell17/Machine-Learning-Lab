# Offline face tracking

The original camera exercise used a device-specific cascade and serial controller. This portable version uses the OpenCV Haar model and reports offsets for the largest detected box. It has no motor output, camera access or identity matching.

~~~sh
python face_tracking.py
python -m pip install opencv-python-headless
python face_tracking.py local_image.jpg
~~~

The first command checks centre and offset geometry with synthetic boxes. The second example accepts a local image you are allowed to process. The 30-pixel dead band and gain are classroom parameters. No image is saved.

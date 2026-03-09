import cv2

class VideoCamera:
    def __init__(self):
        # Open default camera (0)
        self.video = cv2.VideoCapture(0)
        if not self.video.isOpened():
            raise RuntimeError("Could not start camera.")

    def __del__(self):
        self.video.release()

    def get_frame(self):
        """
        Reads a frame from the camera and converts it to JPEG for streaming.
        Returns: (jpeg_bytes, frame_image)
        """
        success, image = self.video.read()
        if not success:
            return None, None
            
        # Optimize: Resize for faster streaming if needed (optional)
        # image = cv2.resize(image, (640, 480))
        
        # Encode to JPEG
        ret, jpeg = cv2.imencode('.jpg', image)
        return jpeg.tobytes(), image

    def get_image(self):
        """
        Captures a single frame for processing.
        Returns: numpy array of the image (BGR)
        """
        success, image = self.video.read()
        if not success:
            return None
        return image

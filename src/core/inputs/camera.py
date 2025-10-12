from system_configs.pysettings import core_configs as cc
import cv2
import logging

class Camera:
    def __init__(self):
        self.is_streaming = True
        self.index = cc.CAMERA_INDEX

    def run(self):
        stream = cv2.VideoCapture(self.index)

        while self.is_streaming:
            success, frame = stream.read()
            cv2.imshow('Test', frame)
            cv2.waitKey(1)

    def stop_stream(self):
        self.is_streaming = False

    def freeze(self, num_frames = 1):

        pass

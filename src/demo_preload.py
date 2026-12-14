"""Background preloading for the demo: start the slow work the moment a photo is uploaded.

As soon as the image is decoded, a thread runs
  1. entrance detection over all tiles (lowest confidence threshold, so the slider
     only filters), then
  2. if the photo is in the flight data: raycasting every detection onto 3DBAG and
     loading the building footprints.
The Entrance detection and 3D BAG tabs read the results from the job, or show its
progress while it is still running.

The thread never calls Streamlit: it only writes plain attributes on the job, which the
script reads on each rerun. show_progress polls the job and reruns the page when the
part a tab is waiting for is ready.
"""
import threading
from pathlib import Path

import streamlit as st

import door_pipeline as dp

MIN_CONFIDENCE = 0.05

_lock = threading.Lock()
_model = None
_cameras = None


def get_model():
    """The YOLO model, loaded once per server process (shared by all sessions)."""
    global _model
    with _lock:
        if _model is None:
            from ultralytics import YOLO
            _model = YOLO(str(dp.MODEL_PATH))
        return _model


def get_cameras():
    """Camera poses from the flight-data GeoPackage, loaded once per process."""
    global _cameras
    with _lock:
        if _cameras is None:
            _cameras = dp.load_cameras()
        return _cameras


def find_camera(filename):
    cams = get_cameras()
    hit = cams[cams.BESTANDSNAAM == Path(filename).stem]
    return hit.iloc[0] if len(hit) else None


class Cancelled(Exception):
    pass


class PreloadJob:
    """Detection + 3DBAG mapping for one uploaded photo, run in a background thread."""

    def __init__(self, file_id, filename, image, session, building_cache):
        self.file_id = file_id
        self.filename = filename
        self.stage = "starting"      # starting, detecting, mapping, footprints, done, error
        self.done = 0
        self.total = 0
        self.detections = None       # all detections >= MIN_CONFIDENCE, best first
        self.camera = None           # flight-data row, None if the photo is not in it
        self.mapped = None           # raycast result per detection (has a conf column)
        self.footprints = None
        self.error = None
        self.cancelled = False
        self._args = (image, session, building_cache)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self.cancelled = True

    # --- progress, for the UI

    @property
    def fraction(self):
        return self.done / self.total if self.total else 0.0

    @property
    def text(self):
        if self.stage == "starting":
            return "Loading the model..."
        if self.stage == "detecting":
            return f"Detecting building entrances... tile {self.done}/{self.total}"
        if self.stage == "mapping":
            return f"Raycasting entrances onto 3DBAG buildings... {self.done}/{self.total}"
        if self.stage == "footprints":
            return "Loading building footprints..."
        return self.stage

    @property
    def mapping_finished(self):
        """True once the 3D BAG tab has everything it can get from this job."""
        return self.stage in ("done", "error", "cancelled")

    def _progress(self, done, total):
        if self.cancelled:
            raise Cancelled
        self.done, self.total = done, total

    # --- the work

    def _run(self):
        import cv2
        import numpy as np
        import pandas as pd
        from demo_bag import load_footprints, map_detections

        image, session, building_cache = self._args
        try:
            model = get_model()
            img = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            self.stage = "detecting"
            raw = dp.detect_doors(img, model, conf=MIN_CONFIDENCE, nms_iou=0.5,
                                  progress=self._progress)
            del img
            self.detections = raw.sort_values("conf", ascending=False).reset_index(drop=True)

            self.camera = find_camera(self.filename)
            if self.camera is None or self.detections.empty:
                self.stage = "done"
                return

            self.stage, self.done, self.total = "mapping", 0, len(self.detections)
            mapped = map_detections(self.detections, self.camera, session, building_cache,
                                    progress=self._progress)
            self.stage = "footprints"
            footprints = load_footprints(mapped, session)
            self.mapped, self.footprints = mapped, footprints
            self.stage = "done"
        except Cancelled:
            self.stage = "cancelled"
        except Exception as e:
            self.error = str(e)
            self.stage = "error"


@st.fragment(run_every=1.0)
def show_progress(job, ready):
    """Progress bar that polls the job and reruns the page once ready() is true."""
    if ready():
        st.rerun()
    st.progress(job.fraction, text=job.text)

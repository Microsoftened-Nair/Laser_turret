import numpy as np
from scipy.optimize import linear_sum_assignment

class Sort:
    def __init__(self):
        self.tracks = []
        self.next_id = 0

    def update(self, detections):
        updated = []
        for d in detections:
            updated.append([*d, self.next_id])
            self.next_id += 1
        return updated

import numpy as np
from locust import HttpUser, task, between

SAMPLE_IMAGE_28X28 = np.zeros((28, 28), dtype=np.float32).tolist()


class InferenceUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict_single(self):
        self.client.post("/predict", json={"image": SAMPLE_IMAGE_28X28}, name="/predict")
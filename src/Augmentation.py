import cv2
import numpy as np
import random

class ParameterSampler():
    def __init__(self,
                 param_name,
                 mean=None,
                 std=None,
                 u_min=0.0,
                 u_max=1.0,
                 distribution="uniform"):
        
        SUPPORTED_DISTRIBUTIONS = ["deterministic", "uniform", "normal"]
        if distribution  not in SUPPORTED_DISTRIBUTIONS:
            raise ValueError(f"Supported distributions: {SUPPORTED_DISTRIBUTIONS}")


        self.param_name = param_name
        self.mean = mean
        self.std = std

        self.u_min = u_min
        self.u_max = u_max

        self.distribution = distribution
    

    def to_deterministic(self) -> float:
        return self.mean

    def sample(self) -> float:
        if self.distribution == "deterministic":
            return self.to_deterministic()
        
        if self.distribution == "normal":
            return self.std * np.random.randn() + self.mean
        
        return np.random.uniform(low=self.u_min, high=self.u_max)

    def __str__(self):
        pass



class LeafImageAugmenter():
    def __init__(self,
                 max_rotate_degree=20,
                 distortion_jitter=0.15,
                 crop_scale=0.8
                 ):
        pass




# sampler = ParameterSampler(
#     param_name="max_rotate_degree",
#     u_min=5,
#     u_max=30,
#     mean=1.0,
#     std=0.3,
#     distribution="normal"
# )

# for i in range(10):
#     print(sampler.sample())

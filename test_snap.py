import json
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt 

file = "./data/snap/deezer_ego_nets/deezer_edges.json"
with open(file, "r") as f:
    data = json.load(f)

print(len(data))
print("END")

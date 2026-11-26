import pickle
from mesqsim.learn.loader import WindowDataset
ds = WindowDataset("../mesquite_work/outputs/datasets/twin_v1", "val")
g = ds._group("val_KIT_12_v0"); print(g.name, g["x_pod"].shape, len(ds._files))
ds._group("val_KIT_12_v0"); print(len(ds._files))
copy = pickle.loads(pickle.dumps(ds)); print(copy._files, len(ds._files), len(copy.windows))
ds.close(); print(ds._files)
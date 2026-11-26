import time
from torch.utils.data import DataLoader
from mesqsim.learn.loader import WindowDataset, collate
from mesqsim.paths import output_dir


def main()->None:
    ds = WindowDataset(output_dir() / "datasets" / "twin_v1", "train", part=4)
    loader = DataLoader(ds, batch_size=32, shuffle=True,
                        collate_fn=collate, num_workers=4,
                        persistent_workers=True, generator=torch.Generator().manual_seed(0))
    for k, batch in enumerate(loader):
        if k ==0: # the firt batch includes startin the workers
            print({time: (tuple(v.shape),v.dtype) for name, v in batch.items()})
            t0= time.perf_counter()
        elif k == 20:
            print(f"{(time.perf_counter()- t0 )/ 20:.3f} s per batch")
            break

if __name__=="__main__":
    main()
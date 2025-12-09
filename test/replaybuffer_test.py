import tempfile
from tensordict import TensorDict
from torchrl.collectors import SyncDataCollector
from torchrl.data import ReplayBuffer, TED2Flat, LazyMemmapStorage, CompressedListStorage, CompressedListStorageCheckpointer
from torchrl.envs import GymEnv
import torch
import torchrl

def main3():
    env = GymEnv("CartPole-v1")
    env.set_seed(0)
    torch.manual_seed(0)
    collector = SyncDataCollector(env, policy=env.rand_step, total_frames=200, frames_per_batch=200)
    rb = ReplayBuffer(storage=LazyMemmapStorage(200))
    rb.register_save_hook(TED2Flat())
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, data in enumerate(collector):
            rb.extend(data)
            rb.dumps(tmpdir)
        # load the data to represent it
        td = TensorDict.load(tmpdir + "/storage/")
        print(td)

def main2():
    import torch
    from torchrl.data import CompressedListStorage, ReplayBuffer
    from tensordict import TensorDict

    # Create a compressed storage for image data
    #storage = CompressedListStorage(max_size=1000, compression_level=3)
    storage = LazyMemmapStorage(max_size=1000)
    rb = ReplayBuffer(storage=storage, batch_size=5)

    # Add some image data
    images = torch.randn(10, 3, 84, 84)  # Atari-like frames
    data = TensorDict({"obs": images, "item": TensorDict({"id": torch.zeros(10)})}, batch_size=[10])
    rb.register_save_hook(lambda td: td.flatten_keys(separator= "."))
    rb.register_load_hook(lambda td: td.unflatten_keys(separator= "."))
    rb.extend(data)
    print(data)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save the replay buffer to disk
        rb.dumps(tmpdir)
        print(f"Data saved to {tmpdir}")

    # Sample and verify data is decompressed correctly
    sample = rb.sample(3)
    print(sample["obs"].shape)  # torch.Size([3, 3, 84, 84])

def main():
    env = GymEnv("CartPole-v1")
    env.set_seed(0)
    torch.manual_seed(0)

    td: TensorDict = env.rollout(5)

    collector = SyncDataCollector(env, policy=env.rand_step, total_frames=200, frames_per_batch=200)
    rb = ReplayBuffer(storage=CompressedListStorage(200))
    rb_test = ReplayBuffer(storage=CompressedListStorage(200))
    rb.storage.checkpointer = CompressedListStorageCheckpointer()
    rb_test.storage.checkpointer = CompressedListStorageCheckpointer()
    #rb = ReplayBuffer(storage=LazyMemmapStorage(200))
    #rb.register_save_hook(TED2Flat())

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, data in enumerate(collector):
            print(data)
            rb.extend(data)
            rb.dumps(tmpdir)
            rb_test.loads(tmpdir)

            print(rb_test.sample(3))
        # load the data to represent it
        #td = TensorDict.load(tmpdir + "/storage/")

if __name__ == "__main__":
    print(torchrl.__version__)
    main3()
import cv2 as cv
import hydra
import omegaconf
import os

from babybotreprise.vision.v1sh import V1SH
from babybotreprise.utils import register_resolvers
from matplotlib import pyplot as plt
import torch
import numpy as np

def normalize(img, min=None, max=None, norm_thresh=2e-2):
        _m = min if min is not None else img.min()
        _M = max if max is not None else img.max()
        print(f"min: {_m}, max: {_M}")
        if _M - _m < norm_thresh:
            return np.ones_like(img)*0.5
        
        return (img - _m) / (_M - _m)

def normalize2(img):
        img = img - img.mean()
        img = img / img.std()
        return img

IMG_DICT = {
    "lowres_lp": {
        "name": "lowres_logpolar_hnd_ctrl_s47_fpa_jpd_npd_nreps1_right_step",
        "shape": (64, 16),
        "padding_mode": "toroidal",
    },
    "lowres": {
        "name": "lowres_hnd_ctrl_s47_fpa_jpd_npd_nreps1_right_step",
        "shape": (64, 64),
        "padding_mode": "replicate",
    },
    "hires_lp": {
        "name": "logpolar_hnd_ctrl_s47_fpa_jpd_npd_nreps1_right_step",
        "shape": (256, 256),
        "padding_mode": "toroidal",
    },
    "hires": {
        "name": "hires_hnd_ctrl_s47_fpa_jpd_npd_nreps1_right_step",
        "shape": (256, 256),
        "padding_mode": "replicate",
    }
}

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="test")
def main(cfg: omegaconf.DictConfig):


    fig,axes = plt.subplots(len(IMG_DICT), 4, figsize=(18, 18))

    for i, (key, IMG_PARAMS) in enumerate(IMG_DICT.items()):
        v1sh: V1SH = hydra.utils.instantiate(cfg.policy.module.prereaching.target_scheduler.attn_sched.v1sh, device="cpu")
        v1sh = v1sh(padding_mode=IMG_PARAMS["padding_mode"], height=IMG_PARAMS["shape"][0], width=IMG_PARAMS["shape"][1])

        path = os.path.join(os.getcwd(), "plots_local/armreach")

        for step in range(0,500, 100):
            imgname = f"{IMG_PARAMS['name']}_{step}.png"
            imgpath = os.path.join(path, imgname)
            if not os.path.isfile(imgpath):
                print(f"Image {imgpath} not found")
                return
            
            img = cv.imread(imgpath, cv.IMREAD_COLOR)
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

            img = torch.from_numpy(img)
            img = img.permute(2, 0, 1)
            out = v1sh(img)


        values, indexes, superimg = out

        superimg = v1sh._to_np(superimg)
        img = v1sh._to_np(img)

        chroma = v1sh.get_chroma(superimg)
        orientation = v1sh.get_orientation(superimg)
        motion = v1sh.get_motion(superimg)

        chroma = normalize2(chroma)
        orientation = normalize2(orientation)
        motion = normalize2(motion)

        axes[i][0].imshow(img)
        axes[i][1].imshow(chroma[...,0])
        axes[i][2].imshow(orientation[...,0])
        axes[i][3].imshow(motion)

    plt.show()

if __name__ == "__main__":
    register_resolvers()
    main()
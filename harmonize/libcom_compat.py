import os
import shutil
import site
import sys
import types
from pathlib import Path

import cv2
import torch
import torchvision.transforms as transforms


def _real_libcom_dir():
    here = Path(__file__).resolve().parents[1]
    for site_dir in site.getsitepackages():
        candidate = Path(site_dir) / "libcom"
        if candidate.exists() and here not in candidate.parents:
            return candidate
    raise RuntimeError("Could not locate installed libcom package")


def _stub_package(name, path):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    return module


def _prepare_libcom_imports():
    libcom_dir = _real_libcom_dir()
    repo_model_dir = Path(__file__).resolve().parents[1] / "checkpoints" / "libcom"
    os.environ.setdefault("LIBCOM_MODEL_DIR", str(repo_model_dir))
    _stub_package("libcom", libcom_dir)
    _stub_package("libcom.image_harmonization", libcom_dir / "image_harmonization")
    _stub_package("libcom.image_harmonization.source", libcom_dir / "image_harmonization" / "source")
    _stub_package("libcom.harmony_score", libcom_dir / "harmony_score")
    _stub_package("libcom.harmony_score.source", libcom_dir / "harmony_score" / "source")
    return libcom_dir


def get_lbm_unavailable_message():
    libcom_dir = _real_libcom_dir()
    lbm_dir = libcom_dir / "image_harmonization" / "source" / "src" / "lbm"
    if lbm_dir.exists():
        return None
    return (
        "Warning: LBM cannot be probed in this environment because the installed libcom package "
        f"is missing {lbm_dir}. The broken import is "
        "'libcom.image_harmonization.source.src.lbm.inference'."
    )


def _download_pretrained_model(weight_path):
    weight_path = Path(weight_path)
    if weight_path.exists():
        return str(weight_path)

    from huggingface_hub import hf_hub_download

    weight_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Try to download {weight_path.name} to {weight_path.parent}")
    downloaded_path = hf_hub_download(
        repo_id="BCMIZB/Libcom_pretrained_models",
        filename=weight_path.name,
        local_dir=weight_path.parent,
    )
    downloaded_path = Path(downloaded_path)
    if downloaded_path.resolve() != weight_path.resolve():
        shutil.copyfile(downloaded_path, weight_path)
    print("Pretrained model has been stored to ", str(weight_path))
    return str(weight_path)


class PCTNetHarmonizationModel:
    def __init__(self, device=0):
        _prepare_libcom_imports()
        from libcom.image_harmonization.source.pct_net import PCTNet
        from libcom.utils.environment import check_gpu_device

        model_dir = os.environ["LIBCOM_MODEL_DIR"]
        weight_path = os.path.join(model_dir, "pretrained_models", "PCTNet.pth")
        lut_path = os.path.join(model_dir, "pretrained_models", "IdentityLUT33.txt")
        _download_pretrained_model(weight_path)
        _download_pretrained_model(lut_path)

        self.device = check_gpu_device(device)
        self.transformer = transforms.Compose([transforms.ToTensor()])
        model = PCTNet()
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()

    def _preprocess(self, composite_image, composite_mask):
        from libcom.utils.process_image import read_image_opencv, read_mask_opencv

        img = read_image_opencv(composite_image)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = read_mask_opencv(composite_mask) / 255.0
        img_lr = cv2.resize(img, (256, 256))
        mask_lr = cv2.resize(mask, (256, 256))
        img = self.transformer(img).float().to(self.device)
        mask = self.transformer(mask).float().to(self.device)
        img_lr = self.transformer(img_lr).float().to(self.device)
        mask_lr = self.transformer(mask_lr).float().to(self.device)
        return img, mask, img_lr, mask_lr

    @staticmethod
    def _postprocess(outputs):
        if len(outputs.shape) == 4:
            outputs = outputs.squeeze(0)
        outputs = torch.clamp(255.0 * outputs.permute(1, 2, 0), 0, 255).cpu().numpy()
        return cv2.cvtColor(outputs, cv2.COLOR_RGB2BGR)

    @torch.no_grad()
    def __call__(self, composite_image, composite_mask):
        img, mask, img_lr, mask_lr = self._preprocess(composite_image, composite_mask)
        outputs = self.model(img_lr, img, mask_lr, mask)
        return self._postprocess(outputs)


def load_harmony_score_model_class():
    _prepare_libcom_imports()
    from libcom.harmony_score.harmony_score_prediction import HarmonyScoreModel

    HarmonyScoreModel.__init__.__globals__["download_pretrained_model"] = _download_pretrained_model
    return HarmonyScoreModel

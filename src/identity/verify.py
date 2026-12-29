from pathlib import Path

import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

_dev = "cuda" if torch.cuda.is_available() else "cpu"
_mtcnn = MTCNN(image_size=160, margin=20, device=_dev, post_process=True)
_net = InceptionResnetV1(pretrained="vggface2").eval().to(_dev)


def embed(img_pil):
    face = _mtcnn(img_pil.convert("RGB"))
    if face is None:
        return None
    with torch.no_grad():
        e = _net(face.unsqueeze(0).to(_dev)).squeeze().cpu().numpy()
    return e / np.linalg.norm(e)


def verify(suspect_pil, reference_pil, threshold=0.5):
    a, b = embed(suspect_pil), embed(reference_pil)
    if a is None or b is None:
        return {"status": "no_face", "detail": "No face found in " +
                ("suspect" if a is None else "reference") + " image"}
    sim = float(np.dot(a, b))
    return {"status": "ok", "cosine_similarity": sim, "same_person": sim >= threshold,
            "threshold": threshold}


if __name__ == "__main__":
    import sys
    r = verify(Image.open(sys.argv[1]), Image.open(sys.argv[2]))
    print(r)

from keras_cv.models import CLIP

_model = None

def get_encoders():
    global _model
    if _model is None:
        _model = CLIP.from_preset("clip-vit-base-patch32")
    image_encoder = _model.get_layer("image_encoder")
    text_encoder = _model.get_layer("text_encoder")
    return image_encoder, text_encoder

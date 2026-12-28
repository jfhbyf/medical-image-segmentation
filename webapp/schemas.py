from pydantic import BaseModel

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    opset_version: int

class PredictResponse(BaseModel):
    model_version: str
    inference_ms: float
    image_width: int
    image_height: int
    lesion_area_percent: float
    mask_png_base64: str
    overlay_png_base64: str
    disclaimer: str

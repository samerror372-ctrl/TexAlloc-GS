from dataclasses import dataclass
@dataclass
class ModelParams:
    source_path: str
    model_path: str
    sh_degree: int = 3
    images: str = 'images'
    resolution: int = -1
    white_background: bool = False
    data_device: str = 'cpu'
    eval: bool = True

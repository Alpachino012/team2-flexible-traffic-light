import os

from ..utils import ROOT

# One model cache inside the repository, shared by the JupyterLab terminal (which has internet,
# used by src.models.download) and the Slurm GPU jobs (which run offline from this cache).
# Must be set before transformers / huggingface_hub are imported. An existing HF_HOME wins.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

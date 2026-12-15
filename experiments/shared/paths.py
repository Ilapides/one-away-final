"""Repository-relative locations shared by the experiment scripts."""
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
RESULTS = REPO / "results"
SAMPLES = RESULTS / "model_outputs" / "samples"


def results_dir(script):
    """results/<same relative folder as the script under experiments/>, created on first use."""
    d = RESULTS / Path(script).resolve().parent.relative_to(EXP)
    d.mkdir(parents=True, exist_ok=True)
    return d

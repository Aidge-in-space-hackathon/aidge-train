"""! @brief Q3 (e) : la configuration de récupération accepte-t-elle le checkpoint élagué ? (sans entraîner)"""
import commun as C
from aidge_in_space.training.config import FinetuneConfig, preset_configs, PRESETS
from aidge_in_space.training.loop import initial_model, checkpoint_path
from aidge_in_space import ui_training

path = C.OUT / "bmshj2018-factorized_c1_N64_M192_q1_lambda0.0018_ft1_elague.pt"
fields = dict(name="spike", split="splits/viveris.json", mode="gris", base="factorized", quality=1, init_from=str(path),
              **PRESETS["recuperation"]["fields"])
cfg = FinetuneConfig.from_dict(fields)
cfg.validate()
C.log("config : N", cfg.N, "M", cfg.M, "pruned", {k: v for k, v in cfg.pruned.items() if k != "kept"})
model, parent, pruned = initial_model(cfg)
C.log("initial_model : N", model.N, "M", model.M, "parent", parent, "pruned transmis", pruned is not None)
C.log("checkpoint de sortie :", checkpoint_path(cfg, 7).name)
C.log("_start_kind :", ui_training._start_kind(path))
C.log("finetuned_choices sur le dossier :", [c[0] for c in ui_training.finetuned_choices(C.OUT)])
cfg2 = FinetuneConfig.from_dict({**fields, "quality": 3})
try:
    initial_model(cfg2)
    C.log("qualité 3 : acceptée (N, M viennent de pruned)")
except Exception as e:
    C.log("qualité 3 : refusée :", e)

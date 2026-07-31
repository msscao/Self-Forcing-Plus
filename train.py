import argparse
import os
from omegaconf import OmegaConf

# NOTE: intentionally do NOT import trainer / model / utils here yet. Those
# modules eventually import utils/wan_wrapper.py, whose module-level code
# reads `os.environ["WAN_MODELS_ROOT"]` the first time a model path is
# resolved. We want to set that env var from the config BEFORE any of
# those imports happen (see resolve inside main()).


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true",
                        help="Disable wandb logging. Only used by the diffusion/gan/ode trainers; "
                             "the score_distillation trainer uses TensorBoard exclusively "
                             "(see --disable-tensorboard).")
    parser.add_argument("--disable-tensorboard", action="store_true",
                        help="Disable the TensorBoard SummaryWriter (loss curves / preview videos). "
                             "Only used by the score_distillation trainer.")
    parser.add_argument("--wan-models-root", type=str, default=None,
                        help="Root directory that contains the Wan model folders (e.g. "
                             "Wan2.2-I2V-A14B/high_noise_model/). Overrides the "
                             "WAN_MODELS_ROOT env var and the `wan_models_root` config field. "
                             "Defaults to '/efs/jinggcao/model_cache' if nothing else is set.")

    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    config.no_save = args.no_save
    config.no_visualize = args.no_visualize

    # Resolve WAN_MODELS_ROOT before anything imports utils/wan_wrapper.
    # Priority: --wan-models-root CLI > WAN_MODELS_ROOT env > config.wan_models_root > default.
    resolved_wan_root = (
        args.wan_models_root
        or os.environ.get("WAN_MODELS_ROOT")
        or getattr(config, "wan_models_root", None)
        or "/efs/jinggcao/model_cache"
    )
    os.environ["WAN_MODELS_ROOT"] = resolved_wan_root
    print(f"[train.py] WAN_MODELS_ROOT = {resolved_wan_root}")
    if not os.path.isdir(resolved_wan_root):
        print(f"[train.py] WARNING: WAN_MODELS_ROOT '{resolved_wan_root}' is not a directory. "
              f"Model loading will likely fail.")

    # Now safe to import modules that depend on WAN_MODELS_ROOT at import time.
    from trainer import DiffusionTrainer, GANTrainer, ODETrainer, ScoreDistillationTrainer

    # get the filename of config_path
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb
    config.disable_tensorboard = args.disable_tensorboard

    if config.trainer == "diffusion":
        trainer = DiffusionTrainer(config)
    elif config.trainer == "gan":
        trainer = GANTrainer(config)
    elif config.trainer == "ode":
        trainer = ODETrainer(config)
    elif config.trainer == "score_distillation":
        trainer = ScoreDistillationTrainer(config)
    trainer.train()

    if getattr(trainer, "writer", None) is not None:
        trainer.writer.close()


if __name__ == "__main__":
    main()

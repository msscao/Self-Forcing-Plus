import gc
import logging

from utils.dataset import ShardingLMDBDataset, FLF2VLMDBDataset, cycle
from utils.dataset import TextDataset, TextFolderDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, fsdp_load_full_state_dict, launch_distributed_job
from utils.misc import (
    set_seed,
    merge_dict_list
)
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from model import CausVid, DMD, SiD
import torch
import numpy as np
import imageio
from tqdm import tqdm
import time
import os
try:
    import wandb
except ImportError:
    wandb = None


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_tensorboard = getattr(config, "disable_tensorboard", False)
        self.disable_wandb = getattr(config, "disable_wandb", False)

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        self.writer = None
        if self.is_main_process and not self.disable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir = os.path.join(config.logdir, "tensorboard")
                os.makedirs(tb_dir, exist_ok=True)
                self.writer = SummaryWriter(log_dir=tb_dir)
            except ImportError:
                print("Warning: tensorboard is not installed, logging will be disabled. "
                      "Run `pip install tensorboard` to enable it.")

        # Wandb initialization. Kept off when either (a) the user passed
        # --disable-wandb, or (b) the `wandb` package isn't available, or
        # (c) the config still uses the placeholder WANDB_* values from
        # the defaults (in which case wandb.login would fail on garbage
        # credentials). Login is best-effort: if host/key are unset we let
        # wandb pick up its own env vars / ~/.netrc instead.
        self.wandb_enabled = False
        if self.is_main_process and not self.disable_wandb and wandb is not None:
            try:
                wandb_host = getattr(config, "wandb_host", None)
                wandb_key = getattr(config, "wandb_key", None)
                if (wandb_host and wandb_host != "WANDB_HOST"
                        and wandb_key and wandb_key != "WANDB_KEY"):
                    wandb.login(host=wandb_host, key=wandb_key)

                wandb_entity = getattr(config, "wandb_entity", None)
                wandb_entity = wandb_entity if wandb_entity and wandb_entity != "WANDB_ENTITY" else None
                wandb_project = getattr(config, "wandb_project", None)
                wandb_project = wandb_project if wandb_project and wandb_project != "WANDB_PROJECT" else "self-forcing-plus"

                wandb_save_dir = getattr(config, "wandb_save_dir", "") or config.logdir or None
                if wandb_save_dir:
                    os.makedirs(wandb_save_dir, exist_ok=True)

                wandb.init(
                    config=OmegaConf.to_container(config, resolve=True),
                    name=config.config_name,
                    mode="online",
                    entity=wandb_entity,
                    project=wandb_project,
                    dir=wandb_save_dir,
                )
                self.wandb_enabled = True
                print(f"[wandb] initialized (project={wandb_project}, run={config.config_name})")
            except Exception as e:
                print(f"[wandb] init failed, falling back to tensorboard-only logging: {e}")
                self.wandb_enabled = False

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "causvid":
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        elif config.distribution_loss == "sid":
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if self.config.training_target == "low_noise":
            self.model.high_noise_model = fsdp_wrap(
                self.model.high_noise_model,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=config.high_noise_model_fsdp_wrap_strategy
            )
            self.high_noise_step_list = torch.tensor(config.high_noise_step_list, dtype=torch.long)

        if self.config.i2v or getattr(self.config, "flf2v", False):
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16)

        elif not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if getattr(self.config, "flf2v", False):
            dataset = FLF2VLMDBDataset(config.data_path, max_pair=int(1e8))
        elif self.config.i2v:
            dataset = ShardingLMDBDataset(config.data_path, max_pair=int(1e8))
        else:
            if self.config.data_type == "text_folder":
                data_max_count = config.get("data_max_count", 30000)
                dataset = TextFolderDataset(config.data_path, data_max_count)
            elif self.config.data_type == "text_file":
                dataset = TextDataset(config.data_path)
            else:
                raise ValueError("Invalid data type")
            
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataset = dataset  # kept for fixed-sample preview lookups (e.g. dataset[0])
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        self.ema_weight = config.get("ema_weight", -1.0)
        self.ema_start_step = config.get("ema_start_step", 0)
        self.generator_ema = None
        if (self.ema_weight > 0.0) and (self.step >= self.ema_start_step):
            print(f"Setting up EMA with weight {self.ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        #
        # NOTE: `save()` writes a single combined file at
        # "<logdir>/checkpoint_model_XXXXXX/model.pt" containing
        # {"generator": ..., "critic": ..., "generator_ema": ...} (all as
        # FULL, unsharded state dicts). `resume_ckpt` should point at that
        # "checkpoint_model_XXXXXX" directory. Loading back into an
        # FSDP-wrapped module requires switching to FULL_STATE_DICT mode via
        # `fsdp_load_full_state_dict` (see utils/distributed.py) -- calling
        # `.load_state_dict()` directly while FSDP defaults to
        # SHARDED_STATE_DICT would fail to match keys.
        #
        # This also transparently supports LoRA runs (use_lora=true): peft's
        # `inject_adapter_in_model` only adds `lora_A`/`lora_B` parameters
        # alongside the existing base weights without restructuring the
        # module tree, so the full state dict's key names are unaffected --
        # the same strict=True load works whether or not LoRA is enabled.
        # Only resume from the FULL checkpoint (this "model.pt"), never from
        # a `--lora-only` exported file (convert_checkpoint.py) -- that one
        # is stripped down for deployment/inference only and is missing all
        # the frozen base weights strict loading would need.
        if getattr(config, "resume_ckpt", False):
            print(f"Resuming training from {config.resume_ckpt}")

            # Set resume step
            if getattr(config, "resume_step", False):
                self.step = config.resume_step
                print(f"Resuming from step {self.step}")

            checkpoint_path = os.path.join(config.resume_ckpt, "model.pt")
            if not os.path.exists(checkpoint_path):
                print(f"Warning: checkpoint not found at {checkpoint_path}, skipping resume")
            else:
                print(f"Loading checkpoint from {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location="cpu")

                if "generator" in checkpoint:
                    fsdp_load_full_state_dict(self.model.generator, checkpoint["generator"], strict=True)
                    print("Generator checkpoint loaded successfully")
                else:
                    print("Warning: 'generator' key not found in checkpoint")

                if "critic" in checkpoint:
                    fsdp_load_full_state_dict(self.model.fake_score, checkpoint["critic"], strict=True)
                    print("Critic checkpoint loaded successfully")
                else:
                    print("Warning: 'critic' key not found in checkpoint")

                if "generator_ema" in checkpoint:
                    if self.generator_ema is None and self.ema_weight > 0.0:
                        print("Initializing EMA for resume...")
                        self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)
                    if self.generator_ema is not None:
                        self.generator_ema.load_state_dict(checkpoint["generator_ema"])
                        print("Generator EMA checkpoint loaded successfully")
                else:
                    print("Info: 'generator_ema' key not found in checkpoint (this is expected if "
                          "ema_weight <= 0 or the checkpoint was saved before ema_start_step)")

                del checkpoint

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        # if self.step < config.ema_start_step:
        #     self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

        # Total number of training steps to run before stopping. 0 (default)
        # means run forever (the original behavior). Setting this also
        # enables a tqdm progress bar over the remaining steps in train().
        self.max_steps = getattr(config, "max_steps", 0)

        # Periodic sample-video preview (FLF2V only for now). Uses a fixed
        # sample from the training dataset (index `preview_sample_index`) and
        # a reduced resolution/frame-count so it doesn't compete for memory
        # with the (much larger) FLF2V training shape.
        self.preview_interval = getattr(config, "preview_interval", 0)
        self.preview_sample_index = getattr(config, "preview_sample_index", 0)
        self.preview_num_frames = getattr(config, "preview_num_frames", 21)
        self.preview_height = getattr(config, "preview_height", 480)
        self.preview_width = getattr(config, "preview_width", 832)

        # Teacher-vs-student comparison preview. When enabled (default: on
        # for high_noise training), each preview step will additionally run
        # the frozen teacher (`real_score`) through the same first/last-frame
        # + noise + prompt and save its high_noise-stage output alongside
        # the student's, so you can visually verify that the student is
        # tracking the teacher's distribution as training progresses.
        # `teacher_preview_steps` controls how many DDIM-style flow-matching
        # steps the teacher takes to reach `boundary_step` (10 is usually
        # plenty for a quick sanity check at 480x480x21 latent frames).
        self.enable_teacher_preview = getattr(config, "enable_teacher_preview", True)
        self.teacher_preview_steps = getattr(config, "teacher_preview_steps", 10)
        self.teacher_preview_guidance_scale = getattr(
            config, "teacher_preview_guidance_scale",
            getattr(config, "guidance_scale", 3.5),
        )

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
                "generator_ema": self.generator_ema.state_dict(),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def fwdbwd_one_step(self, batch, train_generator):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        flf2v = getattr(self.config, "flf2v", False)
        if flf2v:
            clean_latent = None
            image_latent = batch["first_latent"].to(
                device=self.device, dtype=self.dtype)
        elif self.config.i2v:
            clean_latent = None
            image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
                device=self.device, dtype=self.dtype)
        else:
            clean_latent = None
            image_latent = None

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            if flf2v:
                first_img = batch["first_img"].to(self.device).squeeze(0)
                last_img = batch["last_img"].to(self.device).squeeze(0)
                y = self.model.vae.run_vae_encoder_flf2v(
                    first_img, last_img, target_video_length=self.config.num_frames)
            elif self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0)
                y = self.model.vae.run_vae_encoder(img)
            else:
                y = None

            if self.config.training_target == "low_noise":
                noise = torch.randn(
                    image_or_video_shape, 
                    device=self.model.device, 
                    dtype=self.model.dtype
                )
                noisy_image_or_video = noise
                for index, current_timestep in enumerate(self.high_noise_step_list):
                    timestep_id = 1000 - torch.ones(
                        noise.shape[:2],
                        device=noise.device,
                        dtype=torch.int64
                    ) * current_timestep
                    flow_pred, noisy_image_or_video = self.model.high_noise_model(
                        noisy_image_or_video=noisy_image_or_video,
                        conditional_dict=conditional_dict,
                        # timestep=timestep,
                        timestep_id=timestep_id,
                        y=y
                    )
                    if index != len(self.high_noise_step_list) - 1:
                        next_timestep_id = 1000 - self.high_noise_step_list[index + 1] * torch.ones(
                            noise.shape[:2], 
                            dtype=torch.long, 
                            device=noise.device
                        )
                        noisy_image_or_video = self.model.scheduler.add_noise_high(
                            noisy_image_or_video.flatten(0, 1),
                            torch.randn_like(noisy_image_or_video.flatten(0, 1)),
                            # flow_pred.flatten(0, 1),
                            # next_timestep.flatten(0, 1),
                            next_timestep_id.flatten(0, 1),
                            self.model.high_noise_model.timestep_bound
                        ).unflatten(0, noisy_image_or_video.shape[:2])
                self.model.x_bound = noisy_image_or_video

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if (self.config.i2v or flf2v) else None,
                y=y
            )

            generator_loss.backward()
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if (self.config.i2v or flf2v) else None,
            y=y
        )

        critic_loss.backward()
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        return critic_log_dict

    @torch.no_grad()
    def run_flf2v_preview(self):
        """
        Periodically generate a short preview video from a fixed FLF2V sample
        using the generator as it currently stands (LoRA weights included),
        and save it to disk / TensorBoard.

        This reuses the exact same backward-simulation machinery used during
        training (`SelfForcingModel._run_generator` -> the cached
        `BidirectionalTrainingPipeline.inference_with_trajectory`), so the
        preview faithfully reflects what the student model (with its current
        few-step `denoising_step_list` schedule) would actually produce at
        inference time -- not a full 50-step teacher-style diffusion.

        To keep this cheap relative to the (much larger) FLF2V training
        shape, it runs at a reduced `preview_height/width/num_frames`
        (configurable, defaults to 480x832x21) rather than the full training
        resolution.

        Must be called on ALL ranks (not just rank 0): `self.model.generator`
        is FSDP-wrapped and requires every rank to execute the same sequence
        of forward calls in lockstep. Only rank 0 decodes/saves the result.
        """
        flf2v = getattr(self.config, "flf2v", False)
        if not flf2v:
            return

        # Fix the RNG state for the duration of the preview so that the
        # *only* thing that changes between successive previews (step 100
        # vs step 200 vs ...) is the model's weights -- not a fresh random
        # noise draw each time. `_run_generator` (model/base.py) samples its
        # initial noise via plain `torch.randn(...)` with no seed argument,
        # so without this the preview would be uncomparable across steps
        # (any visual difference could just be a different random seed,
        # not evidence of learning).
        rng_state = torch.cuda.get_rng_state(self.device)
        torch.cuda.manual_seed(getattr(self.config, "preview_seed", 42))

        sample = self.dataset[self.preview_sample_index]
        prompt = sample["prompts"]

        # sample["first_img"]/["last_img"] are (3, H, W) tensors in [-1, 1]
        # at the *training* resolution; resize down to the preview resolution.
        first_img = F.interpolate(
            sample["first_img"][None], size=(self.preview_height, self.preview_width),
            mode="bicubic", align_corners=False
        )[0]
        last_img = F.interpolate(
            sample["last_img"][None], size=(self.preview_height, self.preview_width),
            mode="bicubic", align_corners=False
        )[0]

        y = self.model.vae.run_vae_encoder_flf2v(
            first_img.to(self.device), last_img.to(self.device),
            target_video_length=self.preview_num_frames,
        )
        lat_f = 1 + (self.preview_num_frames - 1) // 4
        lat_h = self.preview_height // 8
        lat_w = self.preview_width // 8
        preview_shape = [1, lat_f, 16, lat_h, lat_w]

        conditional_dict = self.model.text_encoder(text_prompts=[prompt])

        if self.config.training_target == "low_noise":
            # low_noise's _run_generator reads noise from self.model.x_bound,
            # which is only populated by running the frozen high_noise_model
            # first (same as in fwdbwd_one_step).
            noise = torch.randn(preview_shape, device=self.model.device, dtype=self.model.dtype)
            noisy_image_or_video = noise
            for index, current_timestep in enumerate(self.high_noise_step_list):
                timestep_id = 1000 - torch.ones(
                    noise.shape[:2], device=noise.device, dtype=torch.int64
                ) * current_timestep
                _, noisy_image_or_video = self.model.high_noise_model(
                    noisy_image_or_video=noisy_image_or_video,
                    conditional_dict=conditional_dict,
                    timestep_id=timestep_id,
                    y=y,
                )
                if index != len(self.high_noise_step_list) - 1:
                    next_timestep_id = 1000 - self.high_noise_step_list[index + 1] * torch.ones(
                        noise.shape[:2], dtype=torch.long, device=noise.device
                    )
                    noisy_image_or_video = self.model.scheduler.add_noise_high(
                        noisy_image_or_video.flatten(0, 1),
                        torch.randn_like(noisy_image_or_video.flatten(0, 1)),
                        next_timestep_id.flatten(0, 1),
                        self.model.high_noise_model.timestep_bound
                    ).unflatten(0, noisy_image_or_video.shape[:2])
            self.model.x_bound = noisy_image_or_video
            # For low_noise, `_run_generator` reads its starting point from
            # `self.model.x_bound` (not from `torch.randn`, see
            # model/base.py::_run_generator), so the "shared noise" used by
            # both student and teacher previews below IS this x_bound --
            # do NOT clobber it with None (that used to be a bug: it made
            # `_run_generator` crash with `AttributeError: 'NoneType' object
            # has no attribute 'to'` on the next line down).
            preview_noise = self.model.x_bound
        else:
            # For high_noise, `_run_generator` draws a fresh `torch.randn`
            # (model/base.py) instead of reading `self.model.x_bound`, so we
            # reset it to None here to guarantee no stale value leaks in,
            # and cache the noise ourselves so the teacher preview below can
            # share the exact same starting point as the student.
            self.model.x_bound = None
            preview_noise = torch.randn(preview_shape, device=self.model.device, dtype=self.model.dtype)

        # Temporarily override num_training_frames: for FLF2V, _run_generator
        # always generates exactly `self.model.num_training_frames` latent
        # frames (see model/base.py), so we shrink it to match the preview's
        # (much smaller) latent frame count for the duration of this call.
        original_num_training_frames = self.model.num_training_frames
        self.model.num_training_frames = lat_f
        try:
            # Monkey-patch torch.randn *inside* _run_generator so it picks
            # up our fixed preview noise instead of drawing a fresh one.
            # This keeps the change local (no signature changes to
            # SelfForcingModel._run_generator) while still guaranteeing
            # student and teacher previews share identical initial noise.
            _real_randn = torch.randn
            _shape_ref = tuple(preview_shape)

            def _fixed_randn(*args, **kwargs):
                # `torch.randn(shape, device=..., dtype=...)` is called
                # from _run_generator with the exact preview_shape; match
                # on shape and return our cached noise, otherwise fall
                # through to the real randn.
                if len(args) == 1 and tuple(args[0]) == _shape_ref:
                    return preview_noise
                if len(args) > 1 and tuple(args) == _shape_ref:
                    return preview_noise
                return _real_randn(*args, **kwargs)

            torch.randn = _fixed_randn
            try:
                _, student_pred, _, _ = self.model._run_generator(
                    image_or_video_shape=preview_shape,
                    conditional_dict=conditional_dict,
                    initial_latent=None,
                    y=y,
                )
            finally:
                torch.randn = _real_randn
        finally:
            self.model.num_training_frames = original_num_training_frames

        # ---- Teacher preview: multi-step flow matching with real_score ----
        # (high_noise stage only, from t=1000 down to `boundary_step`)
        teacher_pred = None
        if self.enable_teacher_preview and self.config.training_target == "high_noise":
            teacher_pred = self._run_teacher_preview_high_noise(
                noise=preview_noise,
                conditional_dict=conditional_dict,
                y=y,
                num_steps=self.teacher_preview_steps,
                guidance_scale=self.teacher_preview_guidance_scale,
            )

        if self.is_main_process:
            preview_dir = os.path.join(self.output_path, "previews")
            os.makedirs(preview_dir, exist_ok=True)

            def _decode_and_save(latent, tag):
                video = self.model.vae.decode_to_pixel(latent.to(torch.bfloat16))
                video = (video * 0.5 + 0.5).clamp(0, 1)
                video_np = (video[0].float().permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)

                output_path = os.path.join(preview_dir, f"step_{self.step:06d}_{tag}.mp4")
                try:
                    imageio.mimwrite(output_path, video_np, fps=16, codec="libx264", quality=8)
                    print(f"[preview] saved {output_path}")
                except Exception as e:
                    print(f"[preview] failed to write {tag} video: {e}")

                if self.writer is not None:
                    try:
                        video_thwc = torch.from_numpy(video_np)[None]  # (1, T, H, W, C)
                        video_tensor = video_thwc.permute(0, 1, 4, 2, 3).float() / 255.0  # (1, T, C, H, W)
                        self.writer.add_video(f"preview/{tag}", video_tensor, self.step, fps=16)
                    except Exception as e:
                        print(f"[preview] failed to log {tag} video to tensorboard: {e}")

                if self.wandb_enabled and wandb is not None:
                    try:
                        # wandb.Video expects (T, C, H, W) uint8 or a filepath.
                        wandb.log({f"preview/{tag}": wandb.Video(output_path, caption=f"{tag}@step{self.step}", fps=16, format="mp4")}, step=self.step)
                    except Exception as e:
                        print(f"[preview] failed to log {tag} video to wandb: {e}")

                return video_np

            _decode_and_save(student_pred, "student")
            if teacher_pred is not None:
                _decode_and_save(teacher_pred, "teacher")

        # Restore the RNG state so the fixed preview seed doesn't perturb
        # the main training loop's randomness (noise sampling, dataloader
        # shuffling, etc.) for subsequent steps.
        torch.cuda.set_rng_state(rng_state, self.device)

    @torch.no_grad()
    def _run_teacher_preview_high_noise(self, noise, conditional_dict, y,
                                        num_steps, guidance_scale):
        """
        Multi-step CFG flow-matching denoising with the *frozen* teacher
        (`real_score`, FSDP-wrapped) from t=1000 down to `boundary_step`.

        This mirrors the high_noise half of `scripts/verify_teacher_lora.py`
        but uses the training-time FSDP-wrapped real_score module directly,
        so we don't need to reload the model on disk. The output latent is
        the teacher's estimate of `x_bound` (i.e. the same handoff point
        that the student is being distilled to produce in one/two steps),
        which is what makes it directly comparable to the student's
        `_run_generator` output.
        """
        real_score = self.model.real_score
        # `real_score` is FSDP-wrapped; the underlying WanDiffusionWrapper
        # (with the timestep_bound / scheduler attributes we need) lives at
        # `.module`. FSDP does forward-proxy unknown attribute lookups, but
        # going through `.module` directly is unambiguous.
        real_score_inner = real_score.module if hasattr(real_score, "module") else real_score

        # Set up a dedicated sampling schedule (do NOT clobber the training
        # scheduler's num_train_timestep grid, which other code assumes has
        # length 1000).
        from utils.scheduler import FlowMatchScheduler
        sampling_scheduler = FlowMatchScheduler(
            shift=getattr(self.config, "timestep_shift", 5.0),
            sigma_min=0.0,
            extra_one_step=True,
        )
        sampling_scheduler.set_timesteps(num_steps, training=False)
        sampling_scheduler.timesteps = sampling_scheduler.timesteps.to(self.device)
        sampling_scheduler.sigmas = sampling_scheduler.sigmas.to(self.device)

        # Cache negative prompt for CFG on the same batch/frame layout
        if not getattr(self, "_teacher_uncond_dict", None):
            self._teacher_uncond_dict = self.model.text_encoder(
                text_prompts=[self.config.negative_prompt] * 1
            )
            self._teacher_uncond_dict = {k: v.detach() for k, v in self._teacher_uncond_dict.items()}
        unconditional_dict = self._teacher_uncond_dict

        # Figure out which sampling-step index corresponds to boundary_step
        # (mapped through timestep_shift) -- teacher stops there in the
        # high_noise stage, matching how x_bound is defined.
        boundary_bound = real_score_inner.timestep_bound.to(self.device)
        boundary_idx = torch.argmin((sampling_scheduler.timesteps - boundary_bound).abs()).item()

        latents = noise.clone()
        num_frame = latents.shape[1]
        for i in range(boundary_idx + 1):
            # Match the timestep_id convention used elsewhere in this file
            # (see fwdbwd_one_step): timestep_id = 1000 - raw_step; but the
            # sampling scheduler here already stores post-shift `timesteps`
            # of length num_steps, so we call the wrapper with a synthetic
            # timestep_id that indexes into scheduler.timesteps directly
            # (real_score.forward uses `self.scheduler.timesteps[timestep_id]`
            # on the *WanDiffusionWrapper* scheduler -- which has length
            # 1000 -- so we need to convert our sampling timestep into that
            # frame of reference first).
            cur_t = sampling_scheduler.timesteps[i]
            # Find nearest index in the *training* 1000-step grid used by
            # real_score.scheduler.timesteps.
            training_ts = real_score_inner.scheduler.timesteps.to(self.device)
            tid_scalar = torch.argmin((training_ts - cur_t).abs())
            timestep_id_b = tid_scalar.reshape(1, 1).repeat(latents.shape[0], num_frame).to(torch.long)

            flow_pred_cond, _ = real_score(
                noisy_image_or_video=latents,
                conditional_dict=conditional_dict,
                timestep_id=timestep_id_b,
                y=y,
            )
            flow_pred_uncond, _ = real_score(
                noisy_image_or_video=latents,
                conditional_dict=unconditional_dict,
                timestep_id=timestep_id_b,
                y=y,
            )
            flow_pred = flow_pred_uncond + guidance_scale * (flow_pred_cond - flow_pred_uncond)

            # Euler step on the sampling scheduler's sigma grid.
            sigma = sampling_scheduler.sigmas[i].reshape(1, 1, 1, 1)
            if i + 1 < len(sampling_scheduler.sigmas):
                sigma_next = sampling_scheduler.sigmas[i + 1].reshape(1, 1, 1, 1)
            else:
                sigma_next = torch.zeros_like(sigma)
            latents_flat = latents.flatten(0, 1)
            flow_flat = flow_pred.flatten(0, 1)
            latents_flat = latents_flat + flow_flat * (sigma_next - sigma)
            latents = latents_flat.unflatten(0, latents.shape[:2]).to(torch.bfloat16)

        return latents

    def generate_video(self, pipeline, prompts, image=None):
        batch_size = len(prompts)
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)

            # Encode the input image as the first latent
            initial_latent = pipeline.vae.encode_to_latent(image).to(device="cuda", dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames - 1, 16, 60, 104],
                device="cuda",
                dtype=self.dtype
            )
        else:
            initial_latent = None
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames, 16, 60, 104],
                device="cuda",
                dtype=self.dtype
            )

        video, _ = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=True,
            initial_latent=initial_latent
        )
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        return current_video

    def train(self):
        start_step = self.step

        # tqdm progress bar over the remaining steps (main process only, to
        # avoid N interleaved bars across ranks). If max_steps is unset (0),
        # there's no known total, so tqdm just shows elapsed steps / rate
        # without an ETA -- pass total=None for that case.
        total_steps = self.max_steps if self.max_steps > 0 else None
        pbar = None
        if self.is_main_process:
            pbar = tqdm(
                total=total_steps,
                initial=self.step,
                desc="training",
                dynamic_ncols=True,
            )

        while True:
            if self.max_steps > 0 and self.step >= self.max_steps:
                if self.is_main_process:
                    tqdm.write(f"Reached max_steps={self.max_steps}, stopping.")
                break

            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Train the generator
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
                extras_list = []
                batch = next(self.dataloader)
                extra = self.fwdbwd_one_step(batch, True)
                extras_list.append(extra)
                generator_log_dict = merge_dict_list(extras_list)
                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            extras_list = []
            batch = next(self.dataloader)
            extra = self.fwdbwd_one_step(batch, False)
            extras_list.append(extra)
            critic_log_dict = merge_dict_list(extras_list)
            self.critic_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.ema_start_step) and \
                    (self.generator_ema is None) and (self.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Periodic FLF2V sample-video preview. Must run on all ranks
            # (FSDP forward requires lockstep), so it sits outside any
            # `is_main_process` guard; only the actual video encode/save
            # inside run_flf2v_preview is rank-0-only.
            if self.preview_interval > 0 and (self.step - start_step) > 0 and self.step % self.preview_interval == 0:
                torch.cuda.empty_cache()
                self.run_flf2v_preview()
                torch.cuda.empty_cache()

            # Logging
            postfix = {}
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )

                if self.writer is not None:
                    for key, value in wandb_loss_dict.items():
                        self.writer.add_scalar(f"train/{key}", value, self.step)

                if self.wandb_enabled and wandb is not None:
                    try:
                        wandb.log({f"train/{k}": v for k, v in wandb_loss_dict.items()}, step=self.step)
                    except Exception as e:
                        print(f"[wandb] failed to log train scalars: {e}")

                # Keep the tqdm postfix short: just the two losses that are
                # always present every step.
                postfix = {
                    "gen_loss": f"{wandb_loss_dict.get('generator_loss', float('nan')):.4g}" if TRAIN_GENERATOR else "-",
                    "critic_loss": f"{wandb_loss_dict['critic_loss']:.4g}",
                }

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    iter_time = current_time - self.previous_time
                    if self.writer is not None:
                        self.writer.add_scalar(
                            "train/per_iteration_time", iter_time, self.step)
                    if self.wandb_enabled and wandb is not None:
                        try:
                            wandb.log({"train/per_iteration_time": iter_time}, step=self.step)
                        except Exception as e:
                            print(f"[wandb] failed to log iter time: {e}")
                    postfix["s/it"] = f"{iter_time:.1f}"
                    self.previous_time = current_time

                pbar.set_postfix(postfix)
                pbar.update(1)

        if pbar is not None:
            pbar.close()

        if self.wandb_enabled and wandb is not None:
            try:
                wandb.finish()
            except Exception as e:
                print(f"[wandb] finish() failed: {e}")

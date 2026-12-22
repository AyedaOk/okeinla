"""
Raw denoiser.

Config files are defined as config/denoise_bayer2prgb.yaml and config/denoise_prgb2prgb.yaml

TODO jsonresults
TODO test
"""

import itertools
import argparse
import glob
import hashlib
import logging
import os
import platform
import random
import signal
import shutil
import statistics
import sys
import threading
import time
from typing import Callable, Iterable, Optional

import configargparse
import numpy as np
import psutil
import torch
import tqdm
import yaml

# sys.path.append("..")
from common.libs import json_saver
from common.libs import locking
from common.libs import pt_helpers
from common.libs import pt_losses
from common.libs import utilities
from common.tools import save_src
from rawnind.libs import raw
from rawnind.libs import rawds
from rawnind.libs import rawproc
from rawnind.models import raw_denoiser
from rawnind.models import nafnet
from rawnind.tools import find_best_expname_iteration

# from rawnind.tools.make_openexr_extraraw_files import EXTRARAW_DATA_DPATH
BREAKPOINT_ON_ERROR = False


def finite_backward(loss, optimizer, zero_grad=True):
    if zero_grad:
        optimizer.zero_grad()
    if not torch.isfinite(loss).all():
        raise FloatingPointError('Non-finite training loss; optimizer update refused')
    loss.backward()
    gradients = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
    if gradients and not torch.stack([torch.isfinite(g).all() for g in gradients]).all():
        raise FloatingPointError('Non-finite training gradient; optimizer update refused')


def seed_dataloader_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def error_handler():
    logging.error("error_handler")
    if BREAKPOINT_ON_ERROR:
        breakpoint()
    else:
        exit(1)


class ImageToImageNN:
    CLS_CONFIG_FPATHS = [
        os.path.join("config", "test_reserve.yaml"),
    ]

    def __init__(self, **kwargs):
        # skip if already initialized, by checking for self.device
        if hasattr(self, "device"):
            return

        # initialize subclasses-initialized variables to satisfy the linter
        self.save_dpath: str = None  # type: ignore
        # get args
        if "test_only" in kwargs:
            self.test_only = kwargs["test_only"]
        args = self.get_args(
            ignore_unknown_args=hasattr(self, "test_only") and self.test_only
        )
        if "preset_args" in kwargs:
            vars(args).update(kwargs["preset_args"])
            vars(self).update(kwargs["preset_args"])
        self.__dict__.update(
            vars(args)
        )  # needed here because _get_resume_suffix uses self.loss
        self.autocomplete_args(args)
        self.__dict__.update(vars(args))
        self.configure_reproducibility(args.seed, args.deterministic)
        if not hasattr(self, "test_only"):
            self.test_only = kwargs.get("test_only", False)
        if not self.test_only:
            self.save_args(args)
        self.save_cmd()
        self.device = pt_helpers.get_device(args.device)
        if "cuda" in str(self.device) and not args.deterministic:
            torch.backends.cudnn.benchmark = True  # type: ignore
        # torch.autograd.set_detect_anomaly(True)
        self.__dict__.update(kwargs)

        # get logger
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        log_fpath = os.path.join(
            self.save_dpath, f"{'test' if self.test_only else 'train'}.log"
        )
        logging.basicConfig(
            filename=log_fpath,
            datefmt="%Y-%m-%d %H:%M:%S",
            format="%(asctime)s %(levelname)-8s %(message)s",
            level=logging.DEBUG if self.debug_options else logging.INFO,
            filemode="a" if self.init_step > 0 and os.path.isfile(log_fpath) else "w",
        )
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logging.getLogger().addHandler(console_handler)
        logging.info(" ".join(sys.argv))
        logging.info(f"PID: {os.getpid()}")
        logging.info(f"{self.__dict__=}")

        os.makedirs(os.path.join(self.save_dpath, "saved_models"), exist_ok=True)

        save_src.save_src(
            dest_root_dpath=os.path.join(self.save_dpath, "src"),
            included_dirs=("rawnind", "common"),
        )

        # instantiate model
        self.instantiate_model()
        if self.load_path:
            self.load_model(self.model, self.load_path, device=self.device)

        # init metrics
        metrics = {}
        for metric in self.metrics:
            metrics[metric] = pt_losses.metrics[metric]()
        self.metrics = metrics

    @staticmethod
    def configure_reproducibility(seed: Optional[int], deterministic: bool) -> None:
        if deterministic and seed is None:
            raise ValueError("deterministic training requires --seed")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.deterministic = deterministic
        if deterministic:
            torch.backends.cudnn.benchmark = False

    @staticmethod
    def load_model(model: torch.nn.Module, path: str, device=None) -> None:
        if os.path.isfile(path):
            model.load_state_dict(torch.load(path, map_location=device))
            logging.info(f"Loaded model from {path}")
        else:
            breakpoint()
            raise FileNotFoundError(path)

    def infer(
        self,
        img: torch.Tensor,
        return_dict=False,  # , rgb_xyz_matrix=None, ret_img_only=False, match_gains=True
        iso=None,
    ) -> dict:
        """Return a denoised image (or {reconstructed_image, bpp} if return_dict is True)."""
        with torch.no_grad():
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
            in_channels = img.shape[1]
            assert (
                in_channels == self.in_channels
            ), f"{in_channels=}, {self.in_channels=}; model configuration does not match input image."
            img = img.to(self.device)
            # img = pt_ops.crop_to_multiple(img, 16)
            # if rgb_xyz_matrix is not None:
            #     rgb_xyz_matrix = rgb_xyz_matrix.to(self.device)
            self.model.eval()
            output = self.forward_model(img, {"iso": iso} if iso is not None else None)
            if return_dict:
                if isinstance(output, torch.Tensor):
                    return {"reconstructed_image": output}
                return output
            return output["reconstructed_image"]
        #     output_img = output["reconstructed_image"]
        #     output_img = rawproc.match_gain(img, output_img)
        #     if rgb_xyz_matrix is not None:
        #         output_img = rawproc.camRGB_to_lin_rec2020_images(
        #             output_img, torch.from_numpy(rgb_xyz_matrix).unsqueeze(0)
        #         )
        #         output_img = rawproc.match_gain(img, output_img)
        # if ret_img_only:
        #     return output_img.to(orig_device)
        # output["proc_img"] = output_img.to(orig_device)
        return output

    def forward_model(self, img: torch.Tensor, batch=None):
        return self.model(img)

    @staticmethod
    def get_best_step(
        model_dpath: str,
        suffix: str,
        prefix: str = "val",
        # suffix="combined_loss",
    ) -> dict:
        """Return a dictionary containing step_n: the best step as read from trainres.yaml, fpath: path to the model on that step."""
        jsonfpath = os.path.join(model_dpath, "trainres.yaml")
        if not os.path.isfile(jsonfpath):
            raise FileNotFoundError(
                "get_best_checkpoint: jsonfpath not found: {}".format(jsonfpath)
            )
        results = utilities.load_yaml(jsonfpath, error_on_404=False)
        metric = "{}_{}".format(prefix, suffix)
        try:
            best_step = results["best_step"][metric]
        except KeyError as e:
            raise KeyError(f'"{metric}" not found in {jsonfpath=}') from e
        return {
            "fpath": os.path.join(model_dpath, "saved_models", f"iter_{best_step}.pt"),
            "step_n": best_step,
        }

    @staticmethod
    def get_transfer_function(
        fun_name: str,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        if str(fun_name) == "None":
            return lambda img: img
        elif fun_name == "pq":
            return rawproc.scenelin_to_pq
        elif fun_name == "gamma22":
            return lambda img: rawproc.gamma(img, gamma_val=2.2, in_place=True)
        else:
            raise ValueError(fun_name)

    @staticmethod
    def save_args(args):
        os.makedirs(args.save_dpath, exist_ok=True)
        out_fpath = os.path.join(args.save_dpath, "args.yaml")
        utilities.dict_to_yaml(vars(args), out_fpath)

    def save_cmd(self):
        os.makedirs(self.save_dpath, exist_ok=True)
        out_fpath = os.path.join(
            self.save_dpath, "test_cmd.sh" if self.test_only else "train_cmd.sh"
        )
        cmd = "python " + " ".join(sys.argv)

        with open(out_fpath, "a") as f:
            if f.tell():
                f.write("\n")
            f.write(cmd)

    def get_args(self, ignore_unknown_args: bool = False):
        parser = configargparse.ArgumentParser(
            description=__doc__,
            config_file_parser_class=configargparse.YAMLConfigFileParser,
            default_config_files=self.CLS_CONFIG_FPATHS,
        )
        self.add_arguments(parser)
        if ignore_unknown_args:
            # if hasattr(self, "test_only") and self.test_only:
            return parser.parse_known_args()[0]
        return parser.parse_args()

    def add_arguments(self, parser):
        parser.add_argument(
            "--config",
            is_config_file=True,
            dest="config",
            required=False,
            help="config in yaml format",
        )
        parser.add_argument(
            "--arch",
            help="Model architecture",
            required=True,
            choices=self.ARCHS.keys(),
        )
        parser.add_argument("--funit", help="Filters multiplier", type=int)
        parser.add_argument(
            "--init_step",
            type=int,
            help="Initial step (default: continued from load_path or 0)",
        )
        parser.add_argument(
            "--in_channels",
            type=int,
            help="Number of input channels (3 for profiled RGB, 4 for Bayer)",
            choices=[3, 4],
        )
        parser.add_argument(
            "--expname",
            help="Experiment name (if not specified it is auto-generated and auto-incremented)",
        )
        parser.add_argument(
            "--load_path",
            help="Path of model to load (either model directory or checkpoint filepath), or expname",
        )
        parser.add_argument(
            "--save_dpath",
            help=f"Save directory (default is auto-generated as {self.MODELS_BASE_DPATH}/<expname>)",
        )
        # parser.add_argument(
        #     "--test_only",
        #     help="(used internally by test tools, TODO deprecate in favor of ImageToImageNNTesting)",
        #     action="store_true",
        # )
        parser.add_argument(
            "--device", type=int, help="CUDA device number (-1 for CPU)"
        )
        parser.add_argument("--seed", type=int, help="Random seed")
        parser.add_argument(
            "--deterministic",
            action="store_true",
            help="Use deterministic PyTorch algorithms (slower)",
        )
        parser.add_argument(  # ideally we'd have two sets of debug options for test/train, but oh well
            "--debug_options",
            nargs="*",
            default=[],
            choices=[
                "1thread",
                "timing",
                "learn_validation",
                "output_valtest_images",
                "output_train_images",
                "skip_initial_validation",
                "spam",
                "minimize_threads",
                "small_shm",
                "small_shm_4",
                "toy_dataset",
            ],
            help=f"Debug options",
        )
        parser.add_argument(
            "--metrics",
            nargs=("*"),
            default=[],
            help=f"Validation and test metrics (not used to update the LR): {pt_losses.metrics}",
        )
        parser.add_argument(
            "--match_gain",
            help="When to match gains wrt ground-truth.",
            required=True,
            choices=["input", "output", "never", "target"],
        )

    def autocomplete_args(self, args):
        """
        Auto-complete the following arguments:

        expname: CLASS_NAME_<in_channels>ch<-iteration>
        load_path (optional): can be dpath (autopick best model), expname (autocomplete to dpath), fpath (end-result)
        save_dpath: ../../models/rawnind/<expname>

        to continue:
            determine expname
            determine save_dpath, set load_path accordingly
                or make a function common to save_dpath and load_path
        """
        # generate expname and save_dpath, and (incomplete/dir_only) load_path if continue_training_from_last_model_if_exists
        if not args.expname:
            assert args.save_dpath is None, "incompatible args: save_dpath and expname"
            if not args.config:
                args.expname = self._mk_expname(args)
            else:
                args.expname = utilities.get_leaf(args.config).split(".")[0]
            if args.comment:
                args.expname += "_" + args.comment + "_"

            # handle duplicate expname -> increment
            dup_cnt = None
            while os.path.isdir(
                save_dpath := os.path.join(self.MODELS_BASE_DPATH, args.expname)
            ):
                dup_cnt: int = 1
                while os.path.isdir(f"{save_dpath}-{dup_cnt}"):
                    dup_cnt += 1  # add a number to the last model w/ same expname
                # but load the previous model if continue_training_from_last_model_if_exists or testing
                if args.continue_training_from_last_model_if_exists:
                    if dup_cnt > 1:
                        args.load_path = f"{args.expname}-{dup_cnt - 1}"
                    elif dup_cnt == 1:
                        args.load_path = args.expname
                    else:
                        raise ValueError("bug")
                args.expname = f"{args.expname}-{dup_cnt}"
            # if we want to continue training from last model and there are none from this experiment but fallback_load_path is specified, then load that model and reset the step and learning_rate
            args.save_dpath = save_dpath
        else:
            args.save_dpath = os.path.join(self.MODELS_BASE_DPATH, args.expname)
            os.makedirs(self.MODELS_BASE_DPATH, exist_ok=True)
        # if vars(self).get(
        #    "test_only", False
        # ):  # and args.load_path is None:  args.load_path is the previous best model whereas we want to find the current best one.
        # if self.test_only and args.load_path is None:
        if vars(self).get("test_only", False) and args.load_path is None:
            args.load_path = args.expname
            dup_cnt = None

        def complete_load_path_and_init_step():
            if os.path.isfile(args.load_path) or args.load_path.endswith(".pt"):
                if args.init_step is None:
                    try:
                        args.init_step = int(
                            args.load_path.split(".")[-2].split("_")[-1]
                        )
                    except ValueError as e:
                        logging.warning(
                            f"autocomplete_args: unable to parse init_step from {args.load_path=} ({e=})"
                        )
            else:
                if not os.path.isdir(args.load_path):
                    args.load_path = os.path.join(
                        self.MODELS_BASE_DPATH, args.load_path
                    )
                # FIXME? following line will raise FileNotFoundError if trainres.yaml does not exist

                best_step = self.get_best_step(
                    model_dpath=args.load_path, suffix=self._get_resume_suffix()
                )
                args.load_path = best_step["fpath"]
                # check if there are newer models
                if vars(args).get(
                    "continue_training_from_last_model_if_exists"
                ) and not vars(self).get("test_only", False):
                    # if args.continue_training_from_last_model_if_exists:
                    dup_cnt_load = None if dup_cnt is None else dup_cnt - 1
                    while not os.path.isfile(args.load_path):
                        logging.info(
                            f"warning: {args.load_path} not found, trying previous model"
                        )
                        if not dup_cnt_load:
                            args.load_path = None
                            logging.warning("no model to load")
                            if vars(self).get("test_only", False):
                                raise ValueError(f"No model to load")
                            return
                        if dup_cnt_load > 1:
                            args.load_path = args.load_path.replace(
                                f"-{dup_cnt_load}{os.sep}",
                                f"-{dup_cnt_load - 1}{os.sep}",
                            )
                            dup_cnt_load -= 1
                        elif dup_cnt_load == 1:
                            args.load_path = args.load_path.replace(
                                f"-{dup_cnt_load}{os.sep}", os.sep
                            )
                            dup_cnt_load = None
                        else:
                            raise ValueError("bug")
                if args.init_step is None:
                    args.init_step = best_step["step_n"]

        # breakpoint()
        if args.load_path is None and args.fallback_load_path is not None:
            args.load_path = (
                find_best_expname_iteration.find_latest_model_expname_iteration(
                    args.fallback_load_path
                )
            )
            args.init_step = 0
        if args.load_path:
            try:
                complete_load_path_and_init_step()
            except KeyError as e:
                logging.error(f"KeyError: {e=}; unable to load previous model.")
                args.load_path = None
                args.init_step = 0
        if args.init_step is None:
            args.init_step = 0

        # if args.continue_training_from_last_model and not args.expname:
        #     if not args.load_path:
        #         args.load_path
        #     self.autocomplete_args(args)  # first pass w/ continue: we determine the expname
        if (
            hasattr(self, "test_only")
            and self.test_only
            and "/scratch/" in vars(args).get("noise_dataset_yamlfpaths", "")
        ):
            args.noise_dataset_yamlfpaths = [rawproc.RAWNIND_CONTENT_FPATH]
        # args.load_key_metric = f"val_{self._get_resume_suffix()}"  # this would have been nice for tests to have but not implemented on time


class ImageToImageNNTraining(ImageToImageNN):
    def __init__(self, **kwargs):
        """Initialize an image to image neural network trainer.

        Args:
            launch (bool): launch at init (otherwise user must call training_loop())
            **kwargs can be specified to overwrite configargparse args.
        """
        # skip if already initialized, by checking for self.optimizer
        if hasattr(self, "optimizer"):
            return

        super().__init__(**kwargs)
        self.stop_requested = False
        self.stop_signal = None
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self.request_stop)
            signal.signal(signal.SIGINT, self.request_stop)
        # reset the logging basicConfig in case it's been called before

        self.init_optimizer()
        if self.load_path and not self.reset_optimizer and (
            self.init_step > 0 or not self.reset_optimizer_on_fallback_load_path
        ):
            self.load_model(self.optimizer, self.load_path + ".opt", device=self.device)
        if self.reset_lr or (self.fallback_load_path and self.init_step == 0):
            self.reset_learning_rate()
        res_fpath: str = os.path.join(self.save_dpath, "trainres.yaml")
        self.json_saver = json_saver.YAMLSaver(
            res_fpath, warmup_nsteps=self.warmup_nsteps
        )
        if self.load_path:
            self.json_saver.truncate_after(self.init_step)
            for cached_result in glob.glob(
                os.path.join(self.save_dpath, "val", "iter_*.yaml")
            ):
                try:
                    cached_step = int(
                        os.path.basename(cached_result)
                        .removeprefix("iter_")
                        .removesuffix(".yaml")
                    )
                except ValueError:
                    continue
                if cached_step > self.init_step:
                    os.remove(cached_result)
                    logging.info("Removed stale validation cache %s", cached_result)
        logging.info(f"See {res_fpath} for results.")

        # get training data
        self.get_dataloaders()

        self.lr_adjustment_allowed_step: int = self.patience

        self.transfer = self.get_transfer_function(self.transfer_function)
        self.transfer_vt = self.get_transfer_function(self.transfer_function_valtest)

    def request_stop(self, signum, _frame=None) -> None:
        if not self.stop_requested:
            logging.warning(
                f"received signal {signum}; checkpointing after current optimizer step"
            )
        self.stop_requested = True
        self.stop_signal = signum

    def autocomplete_args(self, args):
        super().autocomplete_args(args)
        if args.microbatch_size < 0 or (args.microbatch_size and (
            args.in_channels != 3 or args.loss not in ("rawforge_detail_loss", "rawforge_no_vgg_loss")
        )):
            raise ValueError("Microbatching requires an RGB RawForge detail or no-VGG loss")
        if args.train_loader_workers is not None and args.train_loader_workers < 0:
            raise ValueError("train_loader_workers must be non-negative")
        if args.loader_prefetch_factor is not None and args.loader_prefetch_factor < 1:
            raise ValueError("loader_prefetch_factor must be positive")
        if not args.val_crop_size:
            args.val_crop_size = args.test_crop_size
        if args.val_reserve is None:
            args.val_reserve = args.test_reserve
        elif set(args.val_reserve) & set(args.test_reserve):
            raise ValueError("val_reserve and test_reserve must contain different scenes")

    def init_optimizer(self):
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.init_lr)

    def adjust_lr(self, validation_losses: dict[str, float], step: int):
        model_improved = False
        for lossn, lossv in validation_losses.items():
            if lossv <= self.best_validation_losses[lossn]:
                logging.info(
                    f"self.best_validation_losses[{lossn}]={self.best_validation_losses[lossn]} <- {lossv=}"
                )
                self.best_validation_losses[lossn] = lossv
                self.lr_adjustment_allowed_step = step + self.patience
                model_improved = True
        if not model_improved and self.lr_adjustment_allowed_step < step:  # adjust lr
            old_lr = self.optimizer.param_groups[0]["lr"]
            for param_group in self.optimizer.param_groups:
                param_group["lr"] *= self.lr_multiplier
            # there is an assertion that len=1 in init
            logging.info(
                f"adjust_lr: {old_lr} -> {self.optimizer.param_groups[0]['lr']}"
            )
            self.json_saver.add_res(step, {"lr": self.optimizer.param_groups[0]["lr"]})
            self.lr_adjustment_allowed_step = step + self.patience

    def reset_learning_rate(self):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.init_lr
        logging.info(f"reset_learning_rate to {self.optimizer.param_groups[0]['lr']}")

    # @classmethod
    def add_arguments(self, parser):
        super().add_arguments(parser)

        parser.add_argument(
            "--disable_retry_wait",
            action="store_true",
            help="Disable 5-second wait after repeated file load failures (for faster debugging)",
        )

        parser.add_argument(
            "--init_lr", type=float, help="Initial learning rate.", required=True
        )
        parser.add_argument(
            "--reset_lr",
            help="Reset learning rate of loaded model. (Defaults to true if fallback_load_path is set and init_step is 0)",
            action="store_true",
        )
        parser.add_argument(
            "--reset_optimizer",
            help="Initialize a fresh optimizer when loading a model checkpoint.",
            action="store_true",
        )
        parser.add_argument(
            "--tot_steps", type=int, help="Number of training steps", required=True
        )
        parser.add_argument(
            "--count_optimizer_updates",
            action="store_true",
            help="Count completed optimizer updates instead of historical nominal steps",
        )
        parser.add_argument("--xtrans_train_fraction", type=float)
        parser.add_argument("--microbatch_size", type=int, default=0)
        parser.add_argument("--train_loader_workers", type=int)
        parser.add_argument("--loader_prefetch_factor", type=int)

        parser.add_argument(
            "--val_interval",
            type=int,
            help="Number of steps between validation",
            required=True,
        )
        parser.add_argument(
            "--test_interval",
            type=int,
            help="Number of steps between tests",
            required=True,
        )

        parser.add_argument(
            "--crop_size", type=int, help="Training (batched) crop size", required=True
        )
        parser.add_argument(
            "--test_crop_size",
            type=int,
            help="Test (single-image) crop size",
            required=True,
        )
        parser.add_argument(
            "--val_crop_size",
            type=int,
            help="Validation (single-image) crop size. default uses test_crop_size",
        )
        parser.add_argument(
            "--val_reserve",
            nargs="*",
            help="Name of images which should be reserved for validation. Defaults to test_reserve for compatibility.",
        )
        parser.add_argument(
            "--test_reserve",
            nargs="*",
            help="Name of images which should be reserved for testing.",
            required=True,
        )
        parser.add_argument(
            "--bayer_only",
            help="Only use images which are available in Bayer format.",
            action=argparse.BooleanOptionalAction,
        )
        parser.add_argument(
            "--transfer_function",
            help="Which transfer function (pq, gamma) is applied before the training loss.",
            required=True,
            choices=["pq", "gamma22", None, "None"],
        )
        parser.add_argument(
            "--transfer_function_valtest",
            help="Which transfer function (pq, gamma) is applied before the training loss in validation and tests.",
            required=True,
            choices=["pq", "gamma22", None, "None"],
        )
        parser.add_argument(
            "--patience", type=int, help="Number of steps to wait before LR updates"
        )
        parser.add_argument("--lr_multiplier", type=float, help="LR update multiplier")
        parser.add_argument(
            "--continue_training_from_last_model_if_exists",
            action="store_true",
            help="Continue the last training whose expname matches",
        )
        parser.add_argument(
            "--fallback_load_path",
            help="Path (or expname) of model to load if continue_training_from_last_model_if_exists is set but no previous models are found. Latest model is auto-detected from base expname",
        )
        parser.add_argument(
            "--reset_optimizer_on_fallback_load_path",
            action="store_true",
            help="Reset the optimizer when loading the fallback_load_path model.",
        )
        parser.add_argument(
            "--comment",
            help="Harmless comment which will appear in the log and be part of the expname",
        )
        parser.add_argument(
            "--num_crops_per_image",
            type=int,
            help="Number of crops per image. (Avoids loading too many large images.)",
            required=True,
        )
        parser.add_argument(
            "--batch_size_clean",
            type=int,
            help="Number of clean images in a batch.",
            required=True,
        )
        parser.add_argument(
            "--batch_size_noisy",
            type=int,
            help="Number of noisy images in a batch.",
            required=True,
        )

        parser.add_argument(
            "--noise_dataset_yamlfpaths",
            nargs="+",
            default=[rawproc.RAWNIND_CONTENT_FPATH],
            help="yaml file describing the paired dataset.",
        )
        parser.add_argument(
            "--clean_dataset_yamlfpaths",
            nargs="+",
            default=rawproc.EXTRARAW_CONTENT_FPATHS,
            help="yaml files describing the unpaired dataset.",
        )
        parser.add_argument(
            "--data_pairing",
            help="How to pair the clean and noisy images (x_y for pair, x_x otherwise).",
            required=True,
            choices=["x_y", "x_x", "y_y"],
        )
        parser.add_argument(
            "--arbitrary_proc_method",
            help="Use arbitrary processing in the input. (values are naive or opencv)",
        )
        parser.add_argument(
            "--warmup_nsteps",
            type=int,
            help="Number of steps to warmup. (Affects saving/loading models which are not considered below this step.)",
        )
        # parser.add_argument(
        #     "--exposure_diff_penalty",
        #     type=float,
        #     help="Penalty between input and reconstructed image (applied to both the network output and its processed version)",
        #     required=True,
        # )

    def validate_or_test(
        self,
        dataloader: Iterable,
        test_name: str,
        sanity_check: bool = False,
        save_individual_results: bool = True,
        save_individual_images: bool = False,  # TODO merge with output_valtest_images (debug_options) and dataloader.OUTPUTS_IMAGE_FILES
    ):
        """Validate/test. Assumes that dataloader returns one image at a time."""
        # validation lock (TODO put in a function)
        own_lock = bypass_lock = printed_lock_warning = False
        lock_fpath = f"validation_{os.uname()[1]}_{os.environ.get('CUDA_VISIBLE_DEVICES', 'unk')}.lock"
        if (platform.node() == "sd" or platform.node() == "bd") and (
            "manproc" not in test_name or self.arbitrary_proc_method == "opencv"
        ):
            bypass_lock = True

        while not own_lock and not bypass_lock:  # and 'manproc' in test_name:
            # the first line of the lock file contains the PID of the process which created it;
            # delete the lock if the process no longer exists
            if os.path.isfile(lock_fpath):
                with open(lock_fpath, "r") as f:
                    try:
                        pid = int(f.readline())
                    except ValueError:
                        pid = 0
                if not psutil.pid_exists(pid):
                    try:
                        os.remove(lock_fpath)
                    except FileNotFoundError:
                        pass
                    logging.warning(
                        f"validate_or_test: {lock_fpath} exists but process {pid} does not exist, deleting lock"
                    )
                elif pid == os.getpid():
                    own_lock = True
                else:
                    if not printed_lock_warning:
                        logging.warning(
                            f"validate_or_test: {lock_fpath} exists (owned by {pid=}), waiting for it to disappear"
                        )
                        printed_lock_warning = True
                    time.sleep(random.random() * 10)
            else:
                # write PID and launch command to lock_fpath
                with open(lock_fpath, "w") as f:
                    f.write(f"{os.getpid()}\n")
                    f.write(" ".join(sys.argv))
                if printed_lock_warning:
                    logging.warning(":)")

        with torch.no_grad():
            losses = {lossn: [] for lossn in (self.loss, *self.metrics)}

            individual_results = {}
            # load individual results if they exist and we care
            if save_individual_results:
                assert test_name is not None
                if "progressive" in test_name:
                    split_str = "_ge" if "ge" in test_name else "_le"
                    common_test_name = test_name.split(split_str)[0]
                elif "manproc_hq" in test_name:
                    common_test_name = test_name.replace("_hq", "")
                elif "manproc_gt" in test_name:
                    common_test_name = test_name.replace("_gt", "")
                elif "manproc_q995" in test_name:
                    common_test_name = test_name.replace("_q995", "")
                elif "manproc_q99" in test_name:
                    common_test_name = test_name.replace("_q99", "")
                else:
                    common_test_name = test_name
                os.makedirs(
                    os.path.join(self.save_dpath, common_test_name), exist_ok=True
                )

                if (
                    "progressive_test" in common_test_name
                    and "manproc" in common_test_name
                ):  # ugly hack to use the same individual_results for both progressive and std tests
                    if "manproc_bostitch" in common_test_name:
                        common_test_name_noprog = "manproc_bostitch"
                    else:
                        common_test_name_noprog = "manproc"
                    individual_results_fpath = os.path.join(
                        self.save_dpath,
                        common_test_name_noprog,
                        f"iter_{self.step_n}.yaml",
                    )
                    os.makedirs(
                        os.path.dirname(individual_results_fpath), exist_ok=True
                    )
                else:
                    individual_results_fpath = os.path.join(
                        self.save_dpath, common_test_name, f"iter_{self.step_n}.yaml"
                    )

                if os.path.isfile(individual_results_fpath):
                    individual_results = yaml.safe_load(open(individual_results_fpath))
                    print(f"Loaded {individual_results_fpath=}")
                else:
                    print(
                        f"No previous individual results {individual_results_fpath=} found"
                    )
            individual_images_dpath = os.path.join(
                self.save_dpath, common_test_name, f"iter_{self.step_n}"
            )
            if (
                save_individual_images
                or "output_valtest_images" in self.debug_options
                or (
                    hasattr(dataloader, "OUTPUTS_IMAGE_FILES")
                    and dataloader.OUTPUTS_IMAGE_FILES
                )
            ):
                os.makedirs(individual_images_dpath, exist_ok=True)
            for i, batch in enumerate(tqdm.tqdm(dataloader)):
                # if dataloader.__name__ == 'batched_iterator':
                #     breakpoint()
                # mk image key

                if "y_fpath" in batch:
                    y_fn = (
                        batch["y_fpath"]
                        if isinstance(batch["y_fpath"], str)
                        else batch["y_fpath"][0]
                    )
                    y_fn = os.path.basename(y_fn)
                    image_key = y_fn
                    # if "gt_fpath" in batch:
                    #     gt_fn = batch["gt_fpath"] if isinstance(batch["gt_fpath"], str) else batch["gt_fpath"][0]
                    #     gt_fn = os.path.basename(gt_fn)
                    #     image_key += f"_aligned_to_{gt_fn}"
                    if "image_set" in batch:
                        image_key = f"{batch['image_set']}_{image_key}"
                    if "gt_fpath" in batch and "aligned_to" not in image_key:
                        gt_fn = (
                            batch["gt_fpath"]
                            if isinstance(batch["gt_fpath"], str)
                            else batch["gt_fpath"][0]
                        )
                        if "aligned_to" in gt_fn and batch["image_set"] in gt_fn:
                            gt_fn = gt_fn.split("_aligned_to_")[0].split(
                                f"{batch['image_set']}_"
                            )[-1]
                        image_key += f"_aligned_to_{os.path.basename(gt_fn)}"
                else:
                    image_key = i

                if "y_fpath" in batch and self.in_channels == 3:
                    image_key = str(image_key) + "_" + hashlib.sha256(
                        repr((batch.get("gt_fpath"), batch["y_fpath"], i)).encode()
                    ).hexdigest()[:16]
                if save_individual_results and image_key in individual_results:
                    for lossn, lossv in individual_results[image_key].items():
                        if lossn not in losses:
                            losses[lossn] = []
                        losses[lossn].append(lossv)
                    # if dataloader.__name__ == 'batched_iterator':
                    #     breakpoint()
                    # print(f"DBG: skipping {image_key} (already known result)")
                    continue
                individual_results[image_key] = {}
                x_crops = batch["x_crops"].to(self.device)
                y_crops = batch["y_crops"].to(
                    self.device, x_crops.dtype
                )  # 2023-08-30: fixed bug w/ match_gain == output: y_crops was always * batch["gain"]
                mask_crops = batch["mask_crops"].to(self.device)
                # print(batch["y_crops"].shape)
                try:
                    model_output = self.forward_model(y_crops, batch)
                    if isinstance(model_output, dict):
                        reconstructed_image, bpp = (
                            model_output["reconstructed_image"],
                            model_output["bpp"],
                        )
                    else:
                        reconstructed_image = model_output
                        bpp = None
                except RuntimeError as e:
                    try:
                        if not bypass_lock:
                            os.remove(lock_fpath)
                    except FileNotFoundError:
                        pass
                    logging.error(
                        f"Error {e} with {batch['gt_fpath']=}, {batch['y_fpath']=}, {y_crops.shape=}, {x_crops.shape=}, {mask_crops.shape=}"
                    )
                    if BREAKPOINT_ON_ERROR:
                        breakpoint()
                    else:
                        exit(1)
                if self.match_gain == "output":
                    processed_output = rawproc.match_gain(x_crops, reconstructed_image)
                else:
                    processed_output = reconstructed_image
                if hasattr(self, "process_net_output"):  # Bayer color transform
                    processed_output = self.process_net_output(
                        processed_output, batch["rgb_xyz_matrix"], x_crops
                    )
                if (
                    "output_valtest_images" in self.debug_options
                ):  # this is pretty ugly :/
                    self._dbg_output_testval_images(
                        batch=batch,
                        processed_output=processed_output,
                        individual_images_dpath=individual_images_dpath,
                        i=i,
                        x_crops=x_crops,
                        y_crops=y_crops,
                        mask_crops=mask_crops,
                    )
                if "net_output_processor_fun" in batch:
                    processed_output_fpath = os.path.join(
                        individual_images_dpath,
                        image_key,
                    )
                    processed_output = batch["net_output_processor_fun"](
                        processed_output, output_fpath=processed_output_fpath
                    )
                else:
                    processed_output = self.transfer_vt(processed_output)
                    x_crops = self.transfer_vt(x_crops)
                # for lossn, lossf in ({self.loss: self.lossf} | self.metrics).items():  # python 38 310 compat

                loss_functions = self.metrics.copy()  # compat
                loss_functions[self.loss] = self.lossf  # compat
                for lossn, lossf in loss_functions.items():  # compat
                    try:
                        lossv = lossf(
                            processed_output * mask_crops, x_crops * mask_crops
                        ).item()
                    except RuntimeError as e:
                        try:
                            if not bypass_lock:
                                os.remove(lock_fpath)
                        except FileNotFoundError:
                            pass
                        logging.error(
                            f"Error {e} with {batch['gt_fpath']=}, {batch['y_fpath']=}, {y_crops.shape=}, {x_crops.shape=}, {processed_output.shape=}, {reconstructed_image.shape=}, {mask_crops.shape=}, {image_key=}"
                        )
                        breakpoint()
                    losses[lossn].append(lossv)
                    logging.debug(f"DBG: {lossn=}, {lossv=}")
                    individual_results[image_key][lossn] = lossv

                if bpp is not None:
                    logging.debug(f"DBG: {bpp=}")
                    if "bpp" not in losses:
                        losses["bpp"] = []
                        losses["combined"] = []
                    losses["bpp"].append(float(bpp))
                    individual_results[image_key]["bpp"] = float(bpp)
                    combined_loss = float(
                        bpp
                        + self.lossf(
                            processed_output * mask_crops, x_crops * mask_crops
                        ).item()
                        * self.train_lambda
                    )
                    losses["combined"].append(combined_loss)
                    individual_results[image_key]["combined"] = combined_loss

                if sanity_check and i >= 1:
                    break

            if save_individual_results:
                # print(individual_results)
                utilities.dict_to_yaml(individual_results, individual_results_fpath)
                # yaml.safe_dump(individual_results, open(individual_results_fpath, "w"))
        torch.cuda.empty_cache()
        try:
            if not bypass_lock:
                os.remove(lock_fpath)
        except FileNotFoundError:
            pass
        try:
            return {lossn: statistics.mean(lossv) for lossn, lossv in losses.items()}
        except statistics.StatisticsError as e:
            logging.error(f"Error {e} with {losses=}")
            breakpoint()

    def training_loop(self):
        last_test_step = last_val_step = self.step_n = self.init_step
        # Run an initial validation and test to ensure everything works well

        validation_losses = self.validate_or_test(
            dataloader=self.cleannoisy_val_dataloader,
            sanity_check="skip_initial_validation" in self.debug_options,
            test_name="val",
        )
        torch.cuda.empty_cache()
        if "skip_initial_validation" in self.debug_options:
            self.best_validation_losses: dict[str, float] = {
                ln: 9001 for ln in validation_losses
            }
            self.lr_adjustment_allowed_step = self.step_n + self.patience
        else:
            logging.info(f"training_loop: {self.step_n=}, {validation_losses=}")
            validation_results = {
                f"val_{lossn + self._get_lossn_extension()}": lossv
                for lossn, lossv in validation_losses.items()
            }
            self.json_saver.add_res(self.step_n, validation_results)
            self.best_validation_losses = {
                lossn: self.json_saver.results["best_val"][
                    f"val_{lossn + self._get_lossn_extension()}"
                ]
                for lossn in validation_losses
            }
            validation_best_steps = [
                self.json_saver.results["best_step"][key]
                for key in validation_results
                if key in self.json_saver.results["best_step"]
            ]
            self.lr_adjustment_allowed_step = (
                max(validation_best_steps, default=self.step_n) + self.patience
            )
        if vars(self).get("in_channels") == 3 and vars(self).get("load_path"):
            if vars(self).get("reset_lr") or vars(self).get("reset_optimizer"):
                self.lr_adjustment_allowed_step = self.init_step + self.patience
            else:
                self.lr_adjustment_allowed_step = self.optimizer.param_groups[0].get(
                    "lr_adjustment_allowed_step", self.lr_adjustment_allowed_step
                )
        # training loop
        while self.step_n < self.tot_steps:
            if self.stop_requested:
                logging.warning(f"stop requested at step {self.step_n}; saving checkpoint")
                self.save_model(self.step_n)
                return
            num_training_steps = min(
                self.val_interval + last_val_step - self.step_n,
                self.test_interval + last_test_step - self.step_n,
                self.tot_steps - self.step_n,
            )
            if "spam" in self.debug_options:
                logging.debug(f"{num_training_steps=} to do")
            training_loss = self.train(
                optimizer=self.optimizer,
                num_steps=num_training_steps,
                dataloader_cc=self.cleanclean_dataloader,
                dataloader_cn=self.cleannoisy_dataloader,
            )
            completed_training_steps = self.last_num_training_steps
            if completed_training_steps == 0:
                logging.warning(
                    f"stop requested at step {self.step_n}; saving checkpoint"
                )
                self.save_model(self.step_n)
                return
            pass_capacity = min(
                num_training_steps,
                len(self.cleanclean_dataloader),
                len(self.cleannoisy_dataloader),
            )
            nominal_training_steps = self.get_nominal_training_steps(
                requested_steps=num_training_steps,
                completed_updates=completed_training_steps,
                pass_capacity=pass_capacity,
                interrupted=self.stop_requested,
                count_optimizer_updates=self.count_optimizer_updates,
            )
            self.step_n += nominal_training_steps
            logging.info(
                f"training_loop: {self.step_n=}, {training_loss=} "
                f"(optimizer_updates={completed_training_steps}, "
                f"nominal_steps={nominal_training_steps})"
            )
            self.json_saver.add_res(
                self.step_n,
                {f"train_{self.loss}": training_loss},
            )
            if self.stop_requested:
                logging.warning(
                    f"stop requested; saving model and optimizer at step {self.step_n}"
                )
                self.save_model(self.step_n)
                return
            if self.step_n >= last_val_step + self.val_interval:
                validation_losses = self.validate_or_test(
                    dataloader=self.cleannoisy_val_dataloader, test_name="val"
                )
                torch.cuda.empty_cache()
                logging.info(f"training_loop: {self.step_n=}, {validation_losses=}")
                self.json_saver.add_res(
                    self.step_n,
                    {
                        f"val_{lossn + self._get_lossn_extension()}": lossv
                        for lossn, lossv in validation_losses.items()
                    },
                )
                last_val_step = self.step_n
                self.adjust_lr(validation_losses=validation_losses, step=self.step_n)
            if self.step_n >= last_test_step + self.test_interval:
                test_losses = self.validate_or_test(
                    dataloader=self.cleannoisy_test_dataloader, test_name="test"
                )
                torch.cuda.empty_cache()
                logging.info(f"training_loop: {self.step_n=}, {test_losses=}")
                self.json_saver.add_res(
                    self.step_n,
                    {
                        f"test_{lossn + self._get_lossn_extension()}": lossv
                        for lossn, lossv in test_losses.items()
                    },
                )
                last_test_step = self.step_n

            self.cleanup_models()
            self.save_model(self.step_n)
            # TODO: if validation_loss[self.loss] > self.failure_threshold:  reset

    @staticmethod
    def get_nominal_training_steps(
        requested_steps: int,
        completed_updates: int,
        pass_capacity: int,
        interrupted: bool,
        count_optimizer_updates: bool = False,
    ) -> int:
        """Preserve historical step labels while checkpointing partial passes."""
        if completed_updates <= 0:
            return 0
        if count_optimizer_updates:
            return completed_updates
        if not interrupted:
            return requested_steps
        if pass_capacity <= 0:
            raise ValueError("training pass capacity must be positive")
        return max(1, round(requested_steps * completed_updates / pass_capacity))

    def get_dataloaders(self) -> None:
        """Instantiate the train/val/test data-loaders into self."""
        class_specific_arguments = {}
        learn_validation = "learn_validation" in self.debug_options
        training_reserve = (
            self.val_reserve
            if learn_validation
            else list(dict.fromkeys((*self.val_reserve, *self.test_reserve)))
        )
        if self.arbitrary_proc_method:
            class_specific_arguments["arbitrary_proc_method"] = (
                self.arbitrary_proc_method
            )
        if self.in_channels == 3:
            cleanclean_dataset_class = (
                rawds.CleanProfiledRGBCleanProfiledRGBImageCropsDataset
            )
            cleannoisy_dataset_class = (
                rawds.CleanProfiledRGBNoisyProfiledRGBImageCropsDataset
            )
            val_dataset_class = (
                rawds.CleanProfiledRGBNoisyProfiledRGBImageCropsValidationDataset
            )
            test_dataloader_class = (
                rawds.CleanProfiledRGBNoisyProfiledRGBImageCropsTestDataloader  # (
                # content_fpath, crop_size, test_reserve
                # )
            )
        elif self.in_channels == 4:
            cleanclean_dataset_class = rawds.CleanProfiledRGBCleanBayerImageCropsDataset
            cleannoisy_dataset_class = rawds.CleanProfiledRGBNoisyBayerImageCropsDataset
            val_dataset_class = (
                rawds.CleanProfiledRGBNoisyBayerImageCropsValidationDataset
            )
            test_dataloader_class = (
                rawds.CleanProfiledRGBNoisyBayerImageCropsTestDataloader
            )  # (
            # content_fpath, crop_size, test_reserve
            # )
            self.color_converter = cleannoisy_dataset_class.camRGB_to_profiledRGB_img
            if vars(self).get("iso_conditioning", False):
                if not self.test_only and self.batch_size_clean != 0:
                    raise ValueError("ISO conditioning requires batch_size_clean: 0")
                class_specific_arguments["include_iso"] = True
        else:
            raise ValueError(f"{self.in_channels=}")

        if not self.test_only:
            # ensure at least one non-zero batch size
            assert self.batch_size_clean > 0 or self.batch_size_noisy > 0

            # If clean batch size is zero, avoid instantiating the clean dataset class
            # (so a valid --clean_dataset_yamlfpaths is not required). Instantiate
            # the noisy dataset first and reuse it for the clean dataloader.
            if self.batch_size_clean == 0:
                cleannoisy_dataset = cleannoisy_dataset_class(
                    content_fpaths=self.noise_dataset_yamlfpaths,
                    num_crops=self.num_crops_per_image,
                    crop_size=self.crop_size,
                    test_reserve=training_reserve,
                    test=learn_validation,
                    bayer_only=self.bayer_only,
                    toy_dataset="toy_dataset" in self.debug_options,
                    data_pairing=self.data_pairing,
                    match_gain=self.match_gain,
                    **class_specific_arguments,
                )
                cleanclean_dataset = cleannoisy_dataset
                # adjust batch sizes to keep totals the same and avoid zero-size loader
                self.batch_size_clean = 1
                self.batch_size_noisy = self.batch_size_noisy - 1

            # Symmetric case: noisy batch size is zero -> instantiate only clean dataset
            elif self.batch_size_noisy == 0:
                cleanclean_dataset = cleanclean_dataset_class(
                    content_fpaths=self.clean_dataset_yamlfpaths,
                    num_crops=self.num_crops_per_image,
                    crop_size=self.crop_size,
                    toy_dataset="toy_dataset" in self.debug_options,
                    **class_specific_arguments,
                )
                cleannoisy_dataset = cleanclean_dataset
                self.batch_size_noisy = 1
                self.batch_size_clean = self.batch_size_clean - 1

            else:
                # both batch sizes > 0: instantiate both normally
                cleanclean_dataset = cleanclean_dataset_class(
                    content_fpaths=self.clean_dataset_yamlfpaths,
                    num_crops=self.num_crops_per_image,
                    crop_size=self.crop_size,
                    toy_dataset="toy_dataset" in self.debug_options,
                    **class_specific_arguments,
                    # test_reserve=self.test_reserve,
                )
                cleannoisy_dataset = cleannoisy_dataset_class(
                    content_fpaths=self.noise_dataset_yamlfpaths,
                    num_crops=self.num_crops_per_image,
                    crop_size=self.crop_size,
                    test_reserve=training_reserve,
                    test=learn_validation,
                    bayer_only=self.bayer_only,
                    toy_dataset="toy_dataset" in self.debug_options,
                    data_pairing=self.data_pairing,
                    match_gain=self.match_gain,
                    **class_specific_arguments,
                )

            small_shm = {"small_shm", "small_shm_4"}.intersection(self.debug_options)
            if "1thread" in self.debug_options:
                num_threads_cc = 0
                num_threads_cn = 0
            elif small_shm:
                num_threads_cc = 1
                num_threads_cn = 3 if "small_shm_4" in self.debug_options else 2
            elif "minimize_threads" in self.debug_options:
                num_threads_cc = self.batch_size_clean
                num_threads_cn = self.batch_size_noisy
            else:
                num_threads_cc = max(
                    self.batch_size_clean + 1, self.batch_size_clean * 2, 3
                )
                num_threads_cn = max(
                    self.batch_size_noisy + 1, int(self.batch_size_noisy * 1.5)
                )
            sampler_cc = sampler_cn = None
            if self.train_loader_workers is not None:
                num_threads_cc = num_threads_cn = self.train_loader_workers
            prefetch = self.loader_prefetch_factor or (1 if small_shm else None)
            fraction = self.xtrans_train_fraction
            if fraction is not None:
                if not 0 < fraction < 1 or self.in_channels != 3 or cleanclean_dataset is not cleannoisy_dataset:
                    raise ValueError("Mixed sampling requires noisy-only RGB training and a fraction between 0 and 1")
                rows = cleannoisy_dataset._dataset
                xtrans = sum(not row["is_bayer"] for row in rows)
                bayer = len(rows) - xtrans
                if not xtrans or not bayer:
                    raise ValueError("Mixed sampling requires both Bayer and X-Trans pairs")
                weights = [(1 - fraction) / bayer if row["is_bayer"] else fraction / xtrans for row in rows]
                sampler_cc = torch.utils.data.WeightedRandomSampler(
                    weights, len(rows), generator=self._make_dataloader_generator(2)
                )
                sampler_cn = torch.utils.data.WeightedRandomSampler(
                    weights, len(rows), generator=self._make_dataloader_generator(3)
                )
            self.cleanclean_dataloader = torch.utils.data.DataLoader(
                dataset=cleanclean_dataset,
                batch_size=self.batch_size_clean,
                shuffle=sampler_cc is None,
                sampler=sampler_cc,
                pin_memory=True,
                num_workers=num_threads_cc,
                drop_last=bool(self.microbatch_size),
                prefetch_factor=prefetch if num_threads_cc else None,
                worker_init_fn=seed_dataloader_worker if self.seed is not None else None,
                generator=self._make_dataloader_generator(0),
            )
            self.cleannoisy_dataloader = torch.utils.data.DataLoader(
                dataset=cleannoisy_dataset,
                batch_size=self.batch_size_noisy,
                shuffle=sampler_cn is None,
                sampler=sampler_cn,
                pin_memory=True,
                num_workers=num_threads_cn,
                drop_last=bool(self.microbatch_size),
                prefetch_factor=prefetch if num_threads_cn else None,
                worker_init_fn=seed_dataloader_worker if self.seed is not None else None,
                generator=self._make_dataloader_generator(1),
            )
            if self.microbatch_size and not min(len(self.cleanclean_dataloader), len(self.cleannoisy_dataloader)):
                raise ValueError("Mixed RGB training requires at least one complete batch per loader")
        # FIXME put back tab
        start_time = time.time()
        cleannoisy_val_dataset = val_dataset_class(
            content_fpaths=self.noise_dataset_yamlfpaths,
            crop_size=self.val_crop_size,
            test_reserve=self.val_reserve,
            bayer_only=self.bayer_only,
            toy_dataset="toy_dataset" in self.debug_options,
            match_gain=self.match_gain,
            data_pairing=self.data_pairing,
            **class_specific_arguments,
        )
        self.cleannoisy_val_dataloader = torch.utils.data.DataLoader(
            dataset=cleannoisy_val_dataset,
            batch_size=1,
            shuffle=False,
        )
        logging.info(f"val_dataloader loading time: {time.time() - start_time}")
        # print('DBG FIXME: test_dataloader is hard-disabled')
        try:
            self.cleannoisy_test_dataloader = test_dataloader_class(
                content_fpaths=self.noise_dataset_yamlfpaths,
                crop_size=self.test_crop_size,
                test_reserve=self.test_reserve,
                bayer_only=self.bayer_only,
                toy_dataset="toy_dataset" in self.debug_options,
                match_gain=self.match_gain,
                **class_specific_arguments,
            )
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f'{e}. Try running with "--noise_dataset_yamlfpaths {rawproc.RAWNIND_CONTENT_FPATH}"?'
            )

    def _make_dataloader_generator(self, offset: int) -> Optional[torch.Generator]:
        if self.seed is None:
            return None
        generator = torch.Generator()
        generator.manual_seed(self.seed + offset)
        return generator

    def save_model(self, step: int) -> None:
        fpath = os.path.join(self.save_dpath, "saved_models", f"iter_{step}.pt")
        torch.save(self.model.state_dict(), fpath)
        if self.in_channels == 3:
            self.optimizer.param_groups[0]["lr_adjustment_allowed_step"] = self.lr_adjustment_allowed_step
        torch.save(self.optimizer.state_dict(), fpath + ".opt")

    def cleanup_models(self):
        keepers: list[str] = [
            f"iter_{step}" for step in self.json_saver.get_best_steps()
        ]
        for fn in os.listdir(os.path.join(self.save_dpath, "saved_models")):
            if fn.partition(".")[0] not in keepers:
                logging.info(
                    f"cleanup_models: rm {os.path.join(self.save_dpath, 'saved_models', fn)}"
                )
                os.remove(os.path.join(self.save_dpath, "saved_models", fn))
        if "output_valtest_images" in self.debug_options:
            if os.path.isdir(os.path.join(self.save_dpath, "visu")):
                for dn in os.listdir(os.path.join(self.save_dpath, "visu")):
                    if dn not in keepers:
                        logging.info(
                            f"cleanup_models: rm -r {os.path.join(self.save_dpath, 'visu', dn)}"
                        )
                        shutil.rmtree(
                            os.path.join(self.save_dpath, "visu", dn),
                            ignore_errors=True,
                        )

    def train(
        self,
        optimizer: torch.optim.Optimizer,
        num_steps: int,
        dataloader_cc: Iterable,
        dataloader_cn: Iterable,
    ) -> float:
        last_time = time.time()
        # for i, batch in enumerate(
        step_losses: list[float] = []
        self.last_num_training_steps = 0
        first_step: bool = True
        i: int = 0
        for batch in itertools.islice(zip(dataloader_cc, dataloader_cn), 0, num_steps):
            if self.stop_requested:
                break
            if "timing" in self.debug_options or "spam" in self.debug_options:
                logging.debug(f"data {i} loading time: {time.time() - last_time}")
                last_time: float = time.time()
            locking.check_pause()
            step_losses.append(
                self.step(
                    batch,
                    optimizer=optimizer,
                    output_train_images=(
                        first_step and "output_train_images" in self.debug_options
                    ),
                )
            )
            self.last_num_training_steps += 1
            if "timing" in self.debug_options or "spam" in self.debug_options:
                logging.debug(f"total step {i} time: {time.time() - last_time}")
                last_time: float = time.time()
                i += 1
            first_step = False
        return statistics.mean(step_losses) if step_losses else float("nan")

    def offline_validation(self):
        """Only validate model (same as in training_loop but called externally / without train)"""
        if "step_n" not in vars(self):
            self.step_n = self.init_step
        logging.info(f"test_and_validate_model: {self.step_n=}")
        if self.step_n not in self.json_saver.results:
            self.json_saver.results[self.step_n] = (
                {}
            )  # this shouldn't happen but sometimes the results file is not properly synchronized and we are stuck with an old version I guess
        if (
            "val_" + self.loss + self._get_lossn_extension()
            not in self.json_saver.results[self.step_n]
        ):
            val_losses = self.validate_or_test(
                dataloader=self.cleannoisy_val_dataloader, test_name="val"
            )
            logging.info(f"validation: {self.step_n=}, {val_losses=}")
            self.json_saver.add_res(
                self.step_n,
                {
                    f"val_{lossn + self._get_lossn_extension()}": lossv
                    for lossn, lossv in val_losses.items()
                },
            )

    def offline_std_test(self):
        """Std test (same as in training but run externally)."""
        if "step_n" not in vars(self):
            self.step_n = self.init_step
        print(f"test_and_validate_model: {self.step_n=}")
        if (
            "test_" + self.loss + self._get_lossn_extension()
            in self.json_saver.results[self.step_n]
        ):
            return
        test_losses = self.validate_or_test(
            dataloader=self.cleannoisy_test_dataloader, test_name="test"
        )
        logging.info(f"test: {self.step_n=}, {test_losses=}")
        self.json_saver.add_res(
            self.step_n,
            {
                f"test_{lossn + self._get_lossn_extension()}": lossv
                for lossn, lossv in test_losses.items()
            },
        )

    def offline_custom_test(
        self, dataloader, test_name: str, save_individual_images=False
    ):
        print(f"custom_test: {test_name=}")
        if not hasattr(self, "step_n"):
            self.step_n = self.init_step
        assert self.step_n != 0, "likely failed to get the right model"
        if f"{test_name}_{self.loss}" in self.json_saver.results[self.step_n]:
            print(
                f"custom_test: {test_name=} already done: {self.json_saver.results[self.step_n]}"
            )
            return
        test_losses = self.validate_or_test(
            dataloader,
            test_name=test_name,
            save_individual_results=True,
            save_individual_images=save_individual_images,
        )
        logging.info(f"test {test_name}: {self.step_n=}, {test_losses=}")
        self.json_saver.add_res(
            self.step_n,
            {
                f"{test_name}_{lossn + self._get_lossn_extension()}": lossv
                for lossn, lossv in test_losses.items()
            },
        )

    def compute_train_loss(
        self,
        mask,
        processed_output,
        processed_gt,
        bpp,
        # approx_exposure_diff: torch.Tensor,
    ) -> torch.Tensor:
        # compute loss
        masked_proc_output = processed_output * mask
        masked_proc_gt = processed_gt * mask
        loss = self.lossf(masked_proc_output, masked_proc_gt)
        loss = loss * vars(self).get("train_lambda", 1.0)
        # penalize exposure difference
        # approx_exposure_diff = (
        #     #    masked_proc_output.mean() - masked_proc_gt.mean()
        #     # ).abs() + (
        #     (reconstructed_image * batch["mask_crops"]).mean()
        #     - (batch["x_crops"] * batch["mask_crops"]).mean()
        # ).abs()
        # approx_exposure_diff = (masked_proc_output.mean() - masked_proc_gt.mean()).abs()
        # if approx_exposure_diff > 0.1:
        #     loss += approx_exposure_diff**2 * self.exposure_diff_penalty

        loss += bpp
        return loss

    # def match_gain_prior_to_rebatch(self, batch):
    ## no longer needed now that it's done in the dataset
    #     for b in batch:
    #         if "y_crops" in b:
    #             b["y_crops"] *= b["gain"].view(len(b["y_crops"]), 1, 1, 1, 1)
    #     return batch

    def _get_lossn_extension(self):
        lossn_extension = ""
        if self.arbitrary_proc_method:
            lossn_extension += ".arbitraryproc"
        elif self.transfer_function_valtest != "pq":
            lossn_extension += f".{self.transfer_function_valtest}"
        return lossn_extension


class PRGBImageToImageNNTraining(ImageToImageNNTraining):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    # def repack_batch(batch: tuple[dict], device: torch.device) -> dict:  # python 38 310 compat
    @staticmethod
    def repack_batch(batch: tuple, device: torch.device) -> dict:
        """
        input:
        tuple of dict(x_crops, y_crops, mask_crops, gain)
        where x_crops, y_crops have dimensions batch_size, num_crops_per_image, ch, h, w,
        mask_crops have dimensions batch_size, num_crops_per_image, h, w
        gain is a float

        output:
        dict(x_crops, y_crops, mask_crops)
        where x_crops, y_crops, mask_crops have dimensions batch_size * num_crops_per_image, ch, h, w

        all repacked data is moved to device
        """
        repacked_batch = dict()
        if "y_crops" not in batch[0]:
            batch[0]["y_crops"] = batch[0]["x_crops"]
        for akey in ("x_crops", "y_crops", "mask_crops"):
            repacked_batch[akey] = torch.cat(
                (
                    batch[0][akey].view(-1, *(batch[0][akey].shape)[2:]),
                    batch[1][akey].view(-1, *(batch[1][akey].shape)[2:]),
                )
            ).to(device)
        return repacked_batch

    def step(
        self,
        batch,
        optimizer: torch.optim.Optimizer,
        output_train_images: bool = False,
        **kwargs,
    ):  # WIP
        # unpack data, flatten intra/inter images, and transfer to device
        # last_time = time.time()
        # if self.match_gain == "input":
        #     batch = self.match_gain_prior_to_rebatch(batch)
        try:
            batch = self.repack_batch(batch, self.device)
        except KeyError as e:
            logging.error(e)
        count = len(batch["y_crops"])
        size = self.microbatch_size or count
        optimizer.zero_grad()
        total = 0.0
        for start in range(0, count, size):
            chunk = {key: value[start:start + size] for key, value in batch.items()}
            loss = self.compute_rgb_loss(chunk, output_train_images, start)
            weight = len(chunk["y_crops"]) / count
            try:
                finite_backward(loss * weight, optimizer, zero_grad=False)
            except FloatingPointError:
                optimizer.zero_grad()
                torch.save(batch, os.path.join(self.save_dpath, "nonfinite_batch.pt"))
                raise
            total += loss.item() * weight
            del loss
        optimizer.step()
        return total

    def compute_rgb_loss(self, batch, output_train_images=False, crop_offset=0):
        model_output = self.model(batch["y_crops"])

        reconstructed_image = model_output
        bpp = 0
        # if self.exposure_diff_penalty > 0:
        #     approx_exposure_diff = self.compute_approx_exposure_diff(
        #         batch["x_crops"],
        #         batch["y_crops"],
        #         reconstructed_image,
        #         batch["mask_crops"],
        #     )
        # else:
        #     approx_exposure_diff = 0
        # print(f"model_output time: {time.time()-last_time}")
        # last_time = time.time()
        # match exposure, apply color profile, apply gamma
        # if 'no_match_gains' in self.debug_options:
        #     processed_output = self.transfer(reconstructed_image)
        #     processed_gt = self.transfer(batch["x_crops"])
        # else:

        if self.match_gain == "output":
            reconstructed_image = rawproc.match_gain(
                batch["x_crops"], reconstructed_image
            )
        else:
            reconstructed_image = reconstructed_image

        if (
            output_train_images
        ):  # FIXME (current copy of bayer version. ideally should be a function but oh well)
            # should output reconstructed_image, batch["y_crops"], batch["x_crops"]
            # print(
            #    f"training {batch['y_crops'].mean((0,2,3))=}, {model_output.mean((0,2,3))=}"
            # )
            visu_save_dir = os.path.join(self.save_dpath, "visu", f"iter_{self.step_n}")
            os.makedirs(visu_save_dir, exist_ok=True)
            for i in range(reconstructed_image.shape[0]):
                raw.hdr_nparray_to_file(
                    reconstructed_image[i].detach().cpu().numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i + crop_offset}_reconstructed.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    (reconstructed_image[i].detach() * batch["mask_crops"][i])
                    .cpu()
                    .numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i + crop_offset}_reconstructed_masked.exr",
                    ),
                    color_profile="lin_rec2020",
                )

                raw.hdr_nparray_to_file(
                    (batch["y_crops"][i]).cpu().numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i + crop_offset}_input.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    batch["x_crops"][i].cpu().numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i + crop_offset}_gt.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    self.transfer(batch["x_crops"][i]).cpu().numpy(),
                    os.path.join(visu_save_dir, f"train_{i + crop_offset}_gt_transfered.exr"),
                    color_profile="lin_rec2020",
                )

        reconstructed_image = self.transfer(reconstructed_image)
        # print(f"processed_output time: {time.time()-last_time}")
        # last_time = time.time()
        gt = self.transfer(batch["x_crops"])
        # if "no_match_gains" not in self.debug_options:
        #     processed_output = rawproc.match_gain(processed_gt, processed_output)
        # print(f"processed_input time: {time.time()-last_time}")
        # last_time = time.time()
        # apply mask, compute loss
        loss = self.compute_train_loss(
            batch["mask_crops"],
            reconstructed_image,
            gt,
            bpp,  # , approx_exposure_diff
        )
        # loss = lossf(
        #     processed_output * batch["mask_crops"],
        #     processed_gt * batch["mask_crops"],
        # )
        # if bpp is not None:
        #     loss = loss * self.train_lambda + bpp
        # print(f"loss time: {time.time()-last_time}")
        # last_time = time.time()
        return loss

    def _dbg_output_testval_images(
        self,
        batch,
        processed_output,
        individual_images_dpath,
        i,
        x_crops,
        y_crops,
        mask_crops,
    ):
        if isinstance(batch["y_fpath"], list) and len(batch["y_fpath"]) == 1:
            batch["y_fpath"] = batch["y_fpath"][0]
            batch["gt_fpath"] = batch["gt_fpath"][0]
        raw.hdr_nparray_to_file(
            (processed_output * mask_crops)[0].cpu().numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i}_{'' if 'y_fpath' not in batch else batch['y_fpath'].split('/')[-1]}_output_masked.exr",
            ),
            color_profile="lin_rec2020",
        )
        raw.hdr_nparray_to_file(
            processed_output[0].cpu().numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i}_{'' if 'y_fpath' not in batch else batch['y_fpath'].split('/')[-1]}_output.exr",
            ),
            color_profile="lin_rec2020",
        )
        gt_fpath = os.path.join(
            individual_images_dpath,
            f"{i}_{'' if 'gt_fpath' not in batch else batch['gt_fpath'].split('/')[-1]}_gt.exr",
        )
        if not os.path.isfile(gt_fpath):
            raw.hdr_nparray_to_file(
                (x_crops * mask_crops)[0].cpu().numpy(),
                gt_fpath,
                color_profile="lin_rec2020",
            )
        raw.hdr_nparray_to_file(
            (y_crops * mask_crops)[0].cpu().numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i}_{'' if 'y_fpath' not in batch else batch['y_fpath'].split('/')[-1]}_input.exr",
            ),
            color_profile="lin_rec2020",
        )


class BayerImageToImageNN(ImageToImageNN):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def process_net_output(
        self,
        camRGB_images: torch.Tensor,
        rgb_xyz_matrix: torch.Tensor,
        gt_images: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process camRGB output s.t. it becomes closer to the final output.
        1. Match exposure if gt_images is provided
        2. Apply Lin. Rec. 2020 color profile
        3. Apply the Rec. 2100 Perceptual Quantizer (actually do this separately elsewhere)

        Args:
            camRGB_images (torch.Tensor): network output to convert
            rgb_xyz_matrix (torch.Tensor): camRGB to lin_rec2020 conversion matrices
            gt_images (Optional[torch.Tensor], optional): Ground-truth images to match exposure against (if provided). Defaults to None.
        """
        if gt_images is not None and self.match_gain == "output":
            camRGB_images = rawproc.match_gain(
                anchor_img=gt_images, other_img=camRGB_images
            )
        output_images = rawproc.camRGB_to_lin_rec2020_images(
            camRGB_images, rgb_xyz_matrix
        )
        if (
            gt_images is not None and self.match_gain == "output"
        ):  # this is probably overkill
            output_images = rawproc.match_gain(
                anchor_img=gt_images, other_img=output_images
            )
        return output_images

    @staticmethod
    def normalize_iso(iso, device=None, dtype=torch.float32) -> torch.Tensor:
        iso = torch.as_tensor(iso, device=device, dtype=dtype)
        if not torch.isfinite(iso).all() or (iso <= 0).any():
            raise ValueError(f"ISO values must be finite and positive, got {iso}")
        return (torch.log2(iso / 100.0) / 9.0).clamp(0.0, 1.0)

    def forward_model(self, img: torch.Tensor, batch=None):
        if not vars(self).get("iso_conditioning", False):
            return self.model(img)
        if batch is None or batch.get("iso") is None:
            raise ValueError("ISO metadata is required by this model")
        iso = torch.as_tensor(batch["iso"], device=img.device, dtype=img.dtype)
        if iso.ndim == 0:
            iso = iso.repeat(img.shape[0])
        if iso.shape[0] != img.shape[0]:
            raise ValueError(
                f"ISO batch size {iso.shape[0]} does not match image batch {img.shape[0]}"
            )
        return self.model(
            img,
            conditioning=self.normalize_iso(
                iso, device=img.device, dtype=img.dtype
            ),
        )

    def add_arguments(self, parser):
        super().add_arguments(parser)

        parser.add_argument(
            "--preupsample",
            action="store_true",
            help="Upsample bayer image before processing it.",
        )
        parser.add_argument(
            "--iso_conditioning",
            action="store_true",
            help="Append normalized log2 ISO as a constant U-Net input channel.",
        )


class BayerImageToImageNNTraining(ImageToImageNNTraining, BayerImageToImageNN):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @staticmethod
    # def repack_batch(batch: tuple[dict], device: torch.device) -> dict:  # python 38 310 compat
    def repack_batch(batch: tuple, device: torch.device) -> dict:
        """
        input:
        tuple of dict(x_crops, y_crops, mask_crops, rgb_xyz_matrix)
        where x_crops, y_crops have dimensions batch_size, num_crops_per_image, ch, h, w,
        mask_crops have dimensions batch_size, num_crops_per_image, h, w
        and rgb_xyz_matrix have dimensions batch_size, 4, 3

        output:
        dict(x_crops, y_crops, mask_crops, rgb_xyz_matrix)
        where x_crops, y_crops, mask_crops have dimensions batch_size * num_crops_per_image, ch, h, w
        and rgb_xyz_matrix have dimensions batch_size * num_crops_per_image, 4, 3

        all repacked data is moved to device
        """
        repacked_batch: dict = dict()
        for akey in ("x_crops", "y_crops", "mask_crops"):
            repacked_batch[akey] = torch.cat(
                (
                    batch[0][akey].view(-1, *(batch[0][akey].shape)[2:]),
                    batch[1][akey].view(-1, *(batch[1][akey].shape)[2:]),
                )
            ).to(device)

        num_crops_per_image = batch[0]["x_crops"].shape[1]
        repacked_batch["rgb_xyz_matrix"] = torch.cat(
            (
                batch[0]["rgb_xyz_matrix"].repeat_interleave(
                    num_crops_per_image, dim=0
                ),
                batch[1]["rgb_xyz_matrix"].repeat_interleave(
                    num_crops_per_image, dim=0
                ),
            )
        )  # .to(device) # workaround for https://github.com/pytorch/pytorch/issues/86465
        assert (
            repacked_batch["rgb_xyz_matrix"].shape[0]
            == repacked_batch["x_crops"].shape[0]
        )
        if "iso" in batch[0] or "iso" in batch[1]:
            if "iso" not in batch[0] or "iso" not in batch[1]:
                raise ValueError("ISO metadata must be present in both training batches")
            repacked_batch["iso"] = torch.cat(
                (
                    batch[0]["iso"].repeat_interleave(num_crops_per_image),
                    batch[1]["iso"].repeat_interleave(num_crops_per_image),
                )
            ).to(device)
        return repacked_batch

    def step(
        self,
        batch,
        optimizer: torch.optim.Optimizer,
        output_train_images: bool = False,
    ):  # WIP
        # unpack data, flatten intra/inter images, and transfer to device
        # last_time = time.time()
        # if self.match_gain == "input":
        #     batch = self.match_gain_prior_to_rebatch(batch)
        batch = self.repack_batch(batch, self.device)
        # print(f"repacking time: {time.time()-last_time}")
        # last_time = time.time()
        if "timing" in self.debug_options or "spam" in self.debug_options:
            last_time = time.time()

        model_output = self.forward_model(batch["y_crops"], batch)
        reconstructed_image = model_output
        bpp = 0
        if "timing" in self.debug_options or "spam" in self.debug_options:
            logging.debug(f"model time: {time.time() - last_time}")
            last_time = time.time()
        # print(f"model_output time: {time.time()-last_time}")
        # last_time = time.time()
        # match exposure, apply color profile, apply gamma
        # if self.exposure_diff_penalty > 0:
        #     approx_exposure_diff = self.compute_approx_exposure_diff(
        #         batch["x_crops"],
        #         batch["y_crops"],
        #         reconstructed_image,
        #         batch["mask_crops"],
        #     )
        # else:
        #     approx_exposure_diff = 0
        processed_output = self.process_net_output(
            reconstructed_image, batch["rgb_xyz_matrix"], batch["x_crops"]
        )
        if output_train_images:
            # print(
            #    f"training {batch['y_crops'].mean((0,2,3))=}, {model_output.mean((0,2,3))=}"
            # )
            visu_save_dir = os.path.join(self.save_dpath, "visu", f"iter_{self.step_n}")
            os.makedirs(visu_save_dir, exist_ok=True)
            for i in range(reconstructed_image.shape[0]):
                with open(
                    os.path.join(visu_save_dir, f"train_{i}_xyzm.txt"), "w"
                ) as fp:
                    fp.write(f"{batch['rgb_xyz_matrix'][i]}")
                y_processed = (
                    self.process_net_output(
                        rawproc.demosaic(batch["y_crops"][i : i + 1].cpu()),
                        batch["rgb_xyz_matrix"][i : i + 1].cpu(),
                        batch["x_crops"][i : i + 1].cpu(),
                    )
                    .squeeze(0)
                    .numpy()
                )
                raw.hdr_nparray_to_file(
                    y_processed,
                    os.path.join(
                        visu_save_dir,
                        f"train_{i}_debayered_ct_y.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    (processed_output[i].detach() * batch["mask_crops"][i])
                    .cpu()
                    .numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i}_processed_output_masked.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    processed_output[i].detach().cpu().numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i}_processed_output.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    (reconstructed_image[i].detach() * batch["mask_crops"][i])
                    .cpu()
                    .numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i}_output.exr",
                    ),
                    color_profile="lin_rec2020",
                )
                raw.hdr_nparray_to_file(
                    batch["x_crops"][i].cpu().numpy(),
                    os.path.join(
                        visu_save_dir,
                        f"train_{i}_gt.exr",
                    ),
                    color_profile="lin_rec2020",
                )
        processed_output = self.transfer(processed_output)
        # print(f"processed_output time: {time.time()-last_time}")
        # last_time = time.time()
        gt = self.transfer(batch["x_crops"])

        # print(f"processed_input time: {time.time()-last_time}")
        # last_time = time.time()
        # apply mask, compute loss
        if "timing" in self.debug_options or "spam" in self.debug_options:
            logging.debug(f"processing time: {time.time() - last_time}")
            last_time = time.time()
        loss = self.compute_train_loss(
            batch["mask_crops"],
            processed_output,
            gt,
            bpp,  # , approx_exposure_diff
        )

        # print(f"loss time: {time.time()-last_time}")
        # last_time = time.time()
        # backpropagate and optimize
        if "timing" in self.debug_options or "spam" in self.debug_options:
            logging.debug(f"loss time: {time.time() - last_time}")
            last_time = time.time()
        try:
            finite_backward(loss, optimizer)
        except FloatingPointError:
            torch.save(batch, os.path.join(self.save_dpath, "nonfinite_batch.pt"))
            raise
        # print(f"backward time: {time.time()-last_time}")
        # last_time = time.time()

        optimizer.step()
        if "timing" in self.debug_options or "spam" in self.debug_options:
            logging.debug(f"bw+optim: {time.time() - last_time}")
            last_time = time.time()
        # print(f"optimizer time: {time.time()-last_time}")
        # last_time = time.time()
        return loss.item()

    def _dbg_output_testval_images(
        self,
        batch,
        processed_output,
        individual_images_dpath,
        i,
        x_crops,
        y_crops,
        mask_crops,
    ):
        # print(
        #    f"valtest {y_crops.mean((0,2,3))=}, {model_output.mean((0,2,3))=}"
        # )
        with open(
            os.path.join(
                individual_images_dpath,
                f"{i if 'y_fpath' not in batch else batch['y_fpath'][0].split('/')[-1]}_xyzm.txt",
            ),
            "w",
        ) as fp:
            fp.write(f"{batch['rgb_xyz_matrix']}")
        # raw.hdr_nparray_to_file(
        #     reconstructed_image.squeeze(0).cpu().numpy(),
        #     os.path.join(
        #         individual_images_dpath,
        #         f"{i if 'y_fpath' not in batch else batch['y_fpath'][0].split('/')[-1]}_output.exr",
        #     ),
        #     color_profile="lin_rec2020",
        # )
        raw.hdr_nparray_to_file(
            self.process_net_output(
                rawproc.demosaic(batch["y_crops"]),
                batch["rgb_xyz_matrix"],
                batch["x_crops"],
            )
            .squeeze(0)
            .cpu()
            .numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i if 'y_fpath' not in batch else batch['y_fpath'][0].split('/')[-1]}_debayered_ct_y.exr",
            ),
            color_profile="lin_rec2020",
        )
        # breakpoint()
        raw.hdr_nparray_to_file(
            (processed_output * mask_crops).squeeze(0).cpu().numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i if 'y_fpath' not in batch else batch['y_fpath'][0].split('/')[-1]}_processed_output_masked.exr",
            ),
            color_profile="lin_rec2020",
        )
        raw.hdr_nparray_to_file(
            processed_output.squeeze(0).cpu().numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i if 'y_fpath' not in batch else batch['y_fpath'][0].split('/')[-1]}_processed_output.exr",
            ),
            color_profile="lin_rec2020",
        )

        raw.hdr_nparray_to_file(
            x_crops[0].cpu().numpy(),
            os.path.join(
                individual_images_dpath,
                f"{i if 'y_fpath' not in batch else batch['y_fpath'][0].split('/')[-1]}_gt.exr",
            ),
            color_profile="lin_rec2020",
        )
        # raw.hdr_nparray_to_file(
        #     (
        #         self.process_camRGB_batch(y_crops, rgb_xyz_matrix, x_crops)
        #         * mask_crops
        #     )[0]
        #     .cpu()
        #     .numpy(),
        #     os.path.join(visu_save_dir, f"{i}_processed_input.exr"),
        #     color_profile="lin_rec2020",
        # )
        # pt_helpers.sdr_pttensor_to_file(
        #     y_crops, os.path.join(visu_save_dir, f"{i}_input.png")
        # )


class Denoiser(ImageToImageNN):
    MODELS_BASE_DPATH = os.path.join("..", "..", "models", "rawnind_denoise")
    ARCHS = {
        "unet": raw_denoiser.UtNet2,
        "nafnet": nafnet.NAFNet,
        "utnet3": raw_denoiser.UtNet3,
        # "runet": runet.Runet,
        "identity": raw_denoiser.Passthrough,
        # "edsr": edsr.EDSR,
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _get_resume_suffix(self: "DenoiserTraining") -> str:
        return self.loss + self._get_lossn_extension()

    def instantiate_model(self):
        model_kwargs = dict(
            in_channels=self.in_channels,
            funit=self.funit,
            preupsample=vars(self).get("preupsample", False),
        )
        if vars(self).get("iso_conditioning", False):
            model_kwargs["conditioning_channels"] = 1
        self.model: torch.nn.Module = self.ARCHS[self.arch](**model_kwargs).to(
            self.device
        )

    def add_arguments(self, parser):
        super().add_arguments(parser)
        parser.add_argument(
            "--loss",
            help="Distortion loss function",
            choices=pt_losses.losses.keys(),
            required=True,
        )


class BayerDenoiser(Denoiser, BayerImageToImageNN):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class DenoiserTraining(ImageToImageNNTraining, Denoiser):
    CLS_CONFIG_FPATHS = ImageToImageNN.CLS_CONFIG_FPATHS + [
        os.path.join("config", "train_denoise.yaml")
    ]

    def __init__(self, launch=False, **kwargs):
        super().__init__(**kwargs)

        try:
            self.lossf = pt_losses.losses[self.loss]().to(self.device)
        except KeyError:
            raise NotImplementedError(f"{self.loss} not in common.pt_losses.losses")

        assert len(self.optimizer.param_groups) == 1  # match adjust_lr function
        if launch:
            self.training_loop()

    # def add_arguments(self, parser):
    #     super().add_arguments(parser)
    # parser.add_argument(
    #     "--train_gamma",
    #     help="Which gamma is applied to the training loss.",
    #     required=True,
    # )

    def _mk_expname(self, args: configargparse.Namespace) -> str:
        return f"{type(self).__name__}_{args.in_channels}ch"


# class ImageToImageNNTesting(ImageToImageNN):
#     def __init__(self, **kwargs) -> None:
#         """Initialize an image to image neural network tester."""
#         if hasattr(self, 'json_saver'):
#             return
#         super().__init__(**kwargs)
#         res_fpath: str = os.path.join(self.save_dpath, "testres.json")
#         self.json_saver = json_saver.JSONSaver(res_fpath)
#         logging.info(f"See {res_fpath} for results.")

#     def add_arguments(self, parser):
#         super().add_arguments(parser)


def get_and_load_test_object(
    **kwargs,
) -> ImageToImageNN:  # only used in denoise_image.py
    """Load a Bayer or profiled-RGB denoiser from its configuration."""
    parser = configargparse.ArgumentParser(
        description=__doc__,
        config_file_parser_class=configargparse.YAMLConfigFileParser,
    )
    parser.add_argument(
        "--config",
        is_config_file=True,
        dest="config",
        required=False,
        help="config in yaml format",
    )
    parser.add_argument(
        "--arch",
        help="Model architecture",
        required=True,
        choices=Denoiser.ARCHS.keys(),
    )
    parser.add_argument(
        "--in_channels",
        type=int,
        help="Number of input channels (3 for profiled RGB, 4 for Bayer)",
        choices=[3, 4],
        required=True,
    )
    args, _ = parser.parse_known_args()
    if args.arch in Denoiser.ARCHS.keys():
        if args.in_channels == 4:
            test_obj = BayerDenoiser(test_only=True, **kwargs)
        else:
            test_obj = Denoiser(test_only=True, **kwargs)
    else:
        raise NotImplementedError(f"Unknown architecture {args.arch}")
    # if "output_valtest_images" not in test_obj.debug_options:
    #     print("Warning: add --debug_options output_valtest_images to output images.")
    # FIXME actually pretty useless as long as output images overwrite each other, TODO add each name and crop number or create unique names
    test_obj.model = test_obj.model.eval()
    return test_obj


def get_and_load_model(**kwargs):
    """Deprecate if not needed? -- only used in denoise_image.py"""
    return get_and_load_test_object(**kwargs).model
